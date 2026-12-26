"""Base entity for Extended OpenAI Conversation."""

from __future__ import annotations

from collections.abc import AsyncGenerator
import dataclasses
import json
import logging
from typing import TYPE_CHECKING, Any

from openai import AsyncClient, AsyncStream
from openai.types.chat import (
    ChatCompletionAssistantMessageParam,
    ChatCompletionChunk,
    ChatCompletionMessageParam,
    ChatCompletionToolParam,
)
import orjson
import voluptuous as vol

try:
    # HA core >= 2026.9 replaced voluptuous_openapi with probatio, and
    # llm.selector_serializer now returns probatio's UNSUPPORTED sentinel —
    # voluptuous_openapi.convert doesn't recognise it and mangles every schema.
    from probatio import to_openapi as convert
except ImportError:  # HA core <= 2026.8
    from voluptuous_openapi import convert  # type: ignore[no-redef]
import yaml

from homeassistant.components import conversation
from homeassistant.config_entries import ConfigSubentry
from homeassistant.exceptions import TemplateError
from homeassistant.helpers import device_registry as dr, intent, llm, template
from homeassistant.helpers.entity import Entity
from homeassistant.util import slugify

from . import brief
from .const import (
    CONF_CHAT_MODEL,
    CONF_CONTEXT_THRESHOLD,
    CONF_CONTEXT_TRUNCATE_STRATEGY,
    CONF_EXTRA_BODY,
    CONF_FUNCTION_TOOLS,
    CONF_MAX_FUNCTION_CALLS_PER_CONVERSATION,
    CONF_MAX_TOKENS,
    CONF_REASONING_EFFORT,
    CONF_SERVICE_TIER,
    CONF_SHORTEN_TOOL_CALL_ID,
    CONF_TEMPERATURE,
    CONF_TOP_P,
    DEFAULT_CHAT_MODEL,
    DEFAULT_CONF_FUNCTION_TOOLS,
    DEFAULT_CONTEXT_THRESHOLD,
    DEFAULT_CONTEXT_TRUNCATE_STRATEGY,
    DEFAULT_EXTRA_BODY,
    DEFAULT_MAX_FUNCTION_CALLS_PER_CONVERSATION,
    DEFAULT_MAX_TOKENS,
    DEFAULT_REASONING_EFFORT,
    DEFAULT_SERVICE_TIER,
    DEFAULT_SHORTEN_TOOL_CALL_ID,
    DEFAULT_TEMPERATURE,
    DEFAULT_TOP_P,
    DOMAIN,
)
from .exceptions import FunctionNotFound, ParseArgumentsFailed, TokenLengthExceededError
from .functions import get_function
from .helpers import get_model_config

if TYPE_CHECKING:
    from . import ExtendedOpenAIConfigEntry

_LOGGER = logging.getLogger(__name__)

# Max number of back and forth with the LLM to generate a response
MAX_TOOL_ITERATIONS = 20

# Homelab: said to the model, as the user, in the request that follows the last allowed tool call.
# With tool_choice "none" and nothing else, a model that wants one more search returns an empty
# message instead of an answer (Gemma 4 12B, 2026-11-30, 10 of 10; with this line 10 of 10 answer).
LIMIT_NUDGE = (
    "Do not call any more tools. Answer now, in one or two short sentences, from the results "
    "above; if they do not settle it, say what they show."
)


def _messages_at_limit(messages: list[Any], n_requests: int) -> list[Any]:
    """The messages for a request made once the function-call limit is reached.

    The limit can be 0 (no tools at all): then there are no results to answer from and the
    messages go out unchanged.
    """
    if n_requests <= 0:
        return messages
    return [*messages, {"role": "user", "content": LIMIT_NUDGE}]


# Homelab: how the model reports a tool error, and what is said and shown instead. Asking for these
# words in the prompt made volume requests pick the wrong tool more often (2026-12-25).
FAILED_OPENINGS = ("The action failed.", "That action failed.")
FAILED_SPEECH = "Something went wrong."


async def _reword_failure(
    deltas: AsyncGenerator[
        conversation.AssistantContentDeltaDict | conversation.ToolResultContentDeltaDict
    ],
) -> AsyncGenerator[
    conversation.AssistantContentDeltaDict | conversation.ToolResultContentDeltaDict
]:
    """Replace a reply's opening "The action failed." and pass everything else on unchanged.

    Text is held back only while it could still become one of the openings.
    """
    held: str | None = ""  # None once the opening is settled.
    async for delta in deltas:
        text = delta.get("content")
        if held is not None and isinstance(text, str) and set(delta) == {"content"}:
            held += text
            if any(o.startswith(held) and o != held for o in FAILED_OPENINGS):
                continue
            for opening in FAILED_OPENINGS:
                if held.startswith(opening):
                    held = FAILED_SPEECH + held[len(opening) :]
                    break
            yield {"content": held}
            held = None
            continue
        if held:
            yield {"content": held}
            held = None
        yield delta
    if held:
        yield {"content": held}


def _find_function_tool(
    function_tools: list[dict[str, Any]], name: str
) -> dict[str, Any] | None:
    """Return the tool the model named, or None.

    Homelab: the exact name first. Otherwise the one tool whose name differs from it only in
    '-' against '_'. vLLM 0.34's Gemma 4 parser hands `basic-utilities__calculate` back as
    `basic_utilities__calculate` (measured 2026-12-08), and Home Assistant prefixes a tool name
    with a hyphenated API slug when two selected APIs share it, so without this such a call
    ends in FunctionNotFound and the Echo says something went wrong. Two tools whose names
    differ only that way are not guessed between.
    """
    for tool in function_tools:
        if tool["spec"]["name"] == name:
            return tool
    loose = name.replace("-", "_")
    alike = [t for t in function_tools if t["spec"]["name"].replace("-", "_") == loose]
    return alike[0] if len(alike) == 1 else None


def _tool_result_data(content: conversation.ToolResultContent) -> Any:
    """Return the data of a tool result across Home Assistant versions.

    Home Assistant 2026.10 replaced ``ToolResultContent.tool_result`` with
    ``ToolResultContent.result`` (an ``llm.ToolResult``) and deprecated the old
    attribute.
    """
    result = getattr(content, "result", None)
    if result is not None:
        return result.data
    return content.tool_result


def _make_tool_result_content(
    agent_id: str,
    tool_call_id: str,
    tool_name: str,
    data: dict[str, Any],
    *,
    error: bool = False,
) -> conversation.ToolResultContent:
    """Build a ToolResultContent across Home Assistant versions.

    Home Assistant 2026.10 requires ``result=llm.ToolResult(...)`` and no longer
    accepts the ``tool_result`` keyword.
    """
    if hasattr(llm, "ToolResult"):
        return conversation.ToolResultContent(
            agent_id=agent_id,
            tool_call_id=tool_call_id,
            tool_name=tool_name,
            result=llm.ToolResult(data=data, error=error),
        )
    # Home Assistant before 2026.10
    return conversation.ToolResultContent(  # type: ignore[call-arg]
        agent_id=agent_id,
        tool_call_id=tool_call_id,
        tool_name=tool_name,
        tool_result=data,
    )


def _shorten_tool_call_id(tool_call_id: str) -> str:
    """Shorten tool call ID to exactly 9 alphanumeric characters as Mistral requires."""
    import hashlib

    return hashlib.sha256(tool_call_id.encode()).hexdigest()[:9]


def _is_nullable(prop_schema: dict[str, Any]) -> bool:
    """Check if a property schema accepts null."""
    if not isinstance(prop_schema, dict):
        # voluptuous_openapi emits _Unsupported markers for schemas it cannot convert
        return False
    prop_type = prop_schema.get("type")
    if isinstance(prop_type, list):
        return "null" in prop_type
    return prop_type == "null"


def _make_nullable_optional(schema: dict[str, Any]) -> None:
    """Remove nullable properties from required list so LLM treats them as optional.

    Keeps 'name' required since it's semantically required by HA's Assist API
    even though it's typed as nullable.
    """
    if not isinstance(schema, dict):
        return
    if schema.get("type") != "object" or "properties" not in schema:
        return
    required = schema.get("required", [])
    nullable = {
        name
        for name, prop in schema["properties"].items()
        if _is_nullable(prop) and name != "name"
    }
    if nullable:
        schema["required"] = [r for r in required if r not in nullable]
    for prop in schema["properties"].values():
        _make_nullable_optional(prop)


def _adjust_schema(schema: dict[str, Any]) -> None:
    """Adjust the schema to be compatible with OpenAI API."""
    if not isinstance(schema, dict):
        # voluptuous_openapi emits _Unsupported markers for schemas it cannot convert
        return
    schema_type = schema.get("type")

    if schema_type == "object":
        schema.setdefault("strict", True)
        schema.setdefault("additionalProperties", False)
        if "properties" not in schema:
            return

        if "required" not in schema:
            schema["required"] = []

        # Ensure all properties are required
        for prop, prop_info in schema["properties"].items():
            if not isinstance(prop_info, dict):
                continue
            _adjust_schema(prop_info)
            if prop not in schema["required"]:
                prop_info.setdefault("type", "string")
                if not isinstance(prop_info["type"], list):
                    prop_info["type"] = [prop_info["type"], "null"]
                schema["required"].append(prop)

    elif schema_type == "array":
        if "items" not in schema:
            return

        _adjust_schema(schema["items"])


def _format_structured_output(
    schema: vol.Schema, llm_api: llm.APIInstance | None
) -> dict[str, Any]:
    """Format the schema to be compatible with OpenAI API."""
    result: dict[str, Any] = convert(
        schema,
        custom_serializer=(
            llm_api.custom_serializer if llm_api else llm.selector_serializer
        ),
    )

    _adjust_schema(result)

    return result


def _convert_content_to_param(
    chat_content: list[conversation.Content],
    shorten_tool_call_id: bool = False,
) -> list[ChatCompletionMessageParam]:
    """Convert chat log content to OpenAI message format."""
    messages: list[ChatCompletionMessageParam] = []

    for content in chat_content:
        if content.role == "system":
            messages.append({"role": "system", "content": content.content})
        elif content.role == "user":
            messages.append({"role": "user", "content": content.content})
        elif content.role == "assistant":
            msg: ChatCompletionAssistantMessageParam = {"role": "assistant"}
            if content.content:
                msg["content"] = content.content
            if content.tool_calls:
                msg["tool_calls"] = [
                    {
                        "id": _shorten_tool_call_id(tool_call.id)
                        if shorten_tool_call_id
                        else tool_call.id,
                        "type": "function",
                        "function": {
                            "name": tool_call.tool_name,
                            "arguments": json.dumps(tool_call.tool_args),
                        },
                    }
                    for tool_call in content.tool_calls
                ]
            # Some OpenAI-compatible APIs (like Mistral) reject empty tool_calls arrays
            # Remove tool_calls field if it's an empty array to maintain compatibility
            if msg.get("tool_calls") == []:
                msg.pop("tool_calls", None)
            messages.append(msg)
        elif content.role == "tool_result":
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": _shorten_tool_call_id(content.tool_call_id)
                    if shorten_tool_call_id
                    else content.tool_call_id,
                    "content": orjson.dumps(_tool_result_data(content)).decode(),
                }
            )

    return messages


class ExtendedOpenAIBaseLLMEntity(Entity):
    """Extended OpenAI base entity."""

    _attr_has_entity_name = True
    _attr_name = None

    def __init__(
        self, entry: ExtendedOpenAIConfigEntry, subentry: ConfigSubentry
    ) -> None:
        """Initialize the entity."""
        self.entry = entry
        self.subentry = subentry
        self._attr_unique_id = subentry.subentry_id
        self._attr_device_info = dr.DeviceInfo(
            identifiers={(DOMAIN, subentry.subentry_id)},
            name=subentry.title,
            manufacturer="OpenAI",
            model=subentry.data.get(CONF_CHAT_MODEL, DEFAULT_CHAT_MODEL),
            entry_type=dr.DeviceEntryType.SERVICE,
        )

    @property
    def _client(self) -> AsyncClient:
        """Return the OpenAI client."""
        return self.entry.runtime_data

    async def _async_handle_chat_log(
        self,
        chat_log: conversation.ChatLog,
        function_tools: list[dict[str, Any]],
        exposed_entities: list[dict[str, Any]],
        llm_context: llm.LLMContext | None = None,
        structure_name: str | None = None,
        structure: vol.Schema | None = None,
    ) -> None:
        """Generate an answer for the chat log with streaming support."""
        options = self.subentry.data
        model = options.get(CONF_CHAT_MODEL, DEFAULT_CHAT_MODEL)
        max_function_calls = options.get(
            CONF_MAX_FUNCTION_CALLS_PER_CONVERSATION,
            DEFAULT_MAX_FUNCTION_CALLS_PER_CONVERSATION,
        )
        shorten_tool_call_id = options.get(
            CONF_SHORTEN_TOOL_CALL_ID,
            DEFAULT_SHORTEN_TOOL_CALL_ID,
        )

        # Get model-specific configuration
        model_config = get_model_config(model)

        messages = _convert_content_to_param(chat_log.content, shorten_tool_call_id)

        # Build functions list from custom functions
        tools: list[ChatCompletionToolParam] = [
            ChatCompletionToolParam(
                type="function",
                function=func_spec["spec"],
            )
            for func_spec in function_tools
        ]

        # Build API parameters based on model configuration
        api_kwargs: dict[str, Any] = {
            "model": model,
            "stream": True,
            "stream_options": {"include_usage": True},
        }

        # Add token limit parameter based on model support
        max_tokens = options.get(CONF_MAX_TOKENS, DEFAULT_MAX_TOKENS)
        if model_config["supports_max_completion_tokens"]:
            api_kwargs["max_completion_tokens"] = max_tokens
        elif model_config["supports_max_tokens"]:
            api_kwargs["max_tokens"] = max_tokens

        # Add top_p if supported
        if model_config["supports_top_p"]:
            api_kwargs["top_p"] = options.get(CONF_TOP_P, DEFAULT_TOP_P)

        # Add temperature if supported
        if model_config["supports_temperature"]:
            api_kwargs["temperature"] = options.get(
                CONF_TEMPERATURE, DEFAULT_TEMPERATURE
            )

        # Add reasoning_effort if supported (o1, o3, o4, gpt-5 models)
        if model_config.get("supports_reasoning_effort"):
            api_kwargs["reasoning_effort"] = options.get(
                CONF_REASONING_EFFORT, DEFAULT_REASONING_EFFORT
            )

        # Add service_tier if supported (o3, o4, gpt-5 models)
        if model_config.get("supports_service_tier"):
            api_kwargs["service_tier"] = options.get(
                CONF_SERVICE_TIER, DEFAULT_SERVICE_TIER
            )

        # Add extra_body if configured — passthrough for OpenAI-compatible
        # backends that accept extra request-body fields (ollama, llama.cpp,
        # vLLM, LM Studio, etc.). E.g. {"chat_template_kwargs":
        # {"enable_thinking": false}} to disable Qwen3 reasoning, or
        # {"cache_prompt": true} for llama.cpp prompt caching. Value is a
        # Jinja-templatable JSON string; empty string disables.
        extra_body_raw = options.get(CONF_EXTRA_BODY, DEFAULT_EXTRA_BODY) or ""
        if extra_body_raw.strip():
            try:
                rendered = template.Template(extra_body_raw, self.hass).async_render(
                    parse_result=False
                )
                if rendered.strip():
                    api_kwargs["extra_body"] = json.loads(rendered)
            except (TemplateError, json.JSONDecodeError) as err:
                _LOGGER.warning("Invalid extra_body for %s, ignoring: %s", model, err)

        # Add structured output format if provided
        if structure is not None:
            api_kwargs["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": slugify(structure_name),
                    "strict": True,
                    "schema": _format_structured_output(structure, chat_log.llm_api),
                },
            }

        # Add tools if available
        tool_kwargs: dict[str, Any] = {}
        if tools:
            tool_kwargs["tools"] = tools
            tool_kwargs["tool_choice"] = "auto"

        # To prevent infinite loops, we limit the number of iterations
        for n_requests in range(MAX_TOOL_ITERATIONS):
            # Update tool_choice based on function call count
            # -1 means unlimited function calls
            at_limit = bool(tools) and 0 <= max_function_calls <= n_requests
            request_messages = messages
            if at_limit:
                tool_kwargs["tool_choice"] = "none"
                request_messages = _messages_at_limit(messages, n_requests)

            _LOGGER.info("Prompt for %s: %s", model, json.dumps(request_messages))

            stream = await self._client.chat.completions.create(
                messages=request_messages,
                **api_kwargs,
                **tool_kwargs,
            )

            # Process stream and collect tool calls
            pending_tool_calls: list[llm.ToolInput] = []

            async for content in chat_log.async_add_delta_content_stream(
                self.entity_id,
                _reword_failure(self._transform_stream(chat_log, stream)),
            ):
                if (
                    isinstance(content, conversation.AssistantContent)
                    and content.tool_calls
                ):
                    pending_tool_calls.extend(content.tool_calls)

            if pending_tool_calls:
                _LOGGER.info("Response Tool Calls %s", pending_tool_calls)

            batch = []
            # Execute custom functions
            for tool_input in pending_tool_calls:
                function_tool = _find_function_tool(
                    function_tools, tool_input.tool_name
                )

                if function_tool is None:
                    raise FunctionNotFound(tool_input.tool_name)

                # Homelab: found under a name that differs only in '-' against '_'. The call
                # goes on under the tool's own name, which is what Home Assistant looks up.
                if function_tool["spec"]["name"] != tool_input.tool_name:
                    _LOGGER.info(
                        "Tool call %s taken as %s",
                        tool_input.tool_name,
                        function_tool["spec"]["name"],
                    )
                    tool_input = dataclasses.replace(
                        tool_input, tool_name=function_tool["spec"]["name"]
                    )

                tool_result_content = await self._execute_function_tool(
                    chat_log,
                    function_tool,
                    tool_input,
                    llm_context,
                    exposed_entities,
                )

                chat_log.async_add_assistant_content_without_tools(tool_result_content)

                batch.append(tool_result_content)

            # Finish before asking for any model text. A normal chat-log addition
            # preserves the Show display without sending streaming speech deltas.
            if (
                n_requests == 0
                and self.entity_id == "conversation.echo_home"
                and not structure
            ):
                reply = brief.confirmation(
                    self.hass, chat_log, llm_context, pending_tool_calls, batch
                )
                if reply is not None:
                    chat_log.async_add_assistant_content_without_tools(reply)
                    return

            # Update messages for next iteration
            messages = _convert_content_to_param(chat_log.content, shorten_tool_call_id)

            # Check if we need to continue (if there are pending tool results)
            if not chat_log.unresponded_tool_results:
                break

            # Homelab: at the limit the model cannot call a tool, so a reply without one is all it
            # will say. Asking again sends the identical request and gets the identical nothing:
            # 18 repeats and 4.5 s before the Echo said "OK." (2026-11-30).
            if at_limit and not pending_tool_calls:
                break

    async def _transform_stream(
        self,
        chat_log: conversation.ChatLog,
        result: AsyncStream[ChatCompletionChunk],
    ) -> AsyncGenerator[
        conversation.AssistantContentDeltaDict | conversation.ToolResultContentDeltaDict
    ]:
        """Transform OpenAI stream to Home Assistant format."""
        current_tool_calls: dict[int, dict[str, Any]] = {}
        first_chunk = True
        # Homelab: reasoning text (vLLM reasoning parsers) is never shown or spoken; count it so a
        # length stop says where the tokens went.
        reasoning_chars = 0
        content_chars = 0

        async for chunk in result:
            _LOGGER.debug("Received chunk: %s", chunk)

            # Signal new assistant message on first chunk
            if first_chunk:
                yield {"role": "assistant"}
                first_chunk = False

            if not chunk.choices:
                # Track usage from final chunk if available
                if chunk.usage:
                    chat_log.async_trace(
                        {
                            "stats": {
                                "input_tokens": chunk.usage.prompt_tokens,
                                "output_tokens": chunk.usage.completion_tokens,
                            }
                        }
                    )
                    if chunk.usage.total_tokens > self.subentry.data.get(
                        CONF_CONTEXT_THRESHOLD, DEFAULT_CONTEXT_THRESHOLD
                    ):
                        await self._truncate_message_history(chat_log)
                continue

            choice = chunk.choices[0]
            delta = choice.delta
            reasoning = getattr(delta, "reasoning_content", None) or getattr(
                delta, "reasoning", None
            )
            if isinstance(reasoning, str):
                reasoning_chars += len(reasoning)

            if delta.content:
                # Ensure content is a string (Mistral might return unexpected types)
                content_value = delta.content
                if not isinstance(content_value, str):
                    _LOGGER.warning(
                        "Received non-string content from API: %s (type: %s)",
                        content_value,
                        type(content_value),
                    )
                    content_value = str(content_value) if content_value else ""
                if content_value:
                    content_chars += len(content_value)
                    yield {"content": content_value}

            if delta.tool_calls:
                for tool_call_delta in delta.tool_calls:
                    idx = tool_call_delta.index
                    if idx not in current_tool_calls:
                        current_tool_calls[idx] = {
                            "id": tool_call_delta.id or "",
                            "name": "",
                            "arguments": "",
                        }

                    if tool_call_delta.function:
                        if tool_call_delta.function.name:
                            current_tool_calls[idx]["name"] = (
                                tool_call_delta.function.name
                            )
                        if tool_call_delta.function.arguments:
                            current_tool_calls[idx]["arguments"] += (
                                tool_call_delta.function.arguments
                            )

            if current_tool_calls and (choice.finish_reason in {"tool_calls", "stop"}):
                # Yield all accumulated tool calls (marked as external since we handle them ourselves)
                tool_calls_list = []
                for idx in sorted(current_tool_calls.keys()):
                    tool_call = current_tool_calls[idx]
                    try:
                        args = json.loads(tool_call["arguments"])
                    except json.JSONDecodeError as err:
                        raise ParseArgumentsFailed(tool_call["arguments"]) from err
                    tool_calls_list.append(
                        llm.ToolInput(
                            id=tool_call["id"],
                            tool_name=tool_call["name"],
                            tool_args=args,
                            external=True,  # Mark as external so ChatLog doesn't try to execute
                        )
                    )
                if tool_calls_list:
                    yield {"tool_calls": tool_calls_list}
                current_tool_calls.clear()
            if choice.finish_reason == "length":
                _LOGGER.warning(
                    "Model hit max_tokens after %d chars of hidden reasoning, %d chars of text"
                    " and %d pending tool call(s)",
                    reasoning_chars,
                    content_chars,
                    len(current_tool_calls),
                )
                raise TokenLengthExceededError(
                    self.subentry.data.get(CONF_MAX_TOKENS, DEFAULT_MAX_TOKENS)
                )

            if choice.finish_reason == "stop":
                break

    def _format_match_failed_error(
        self, err: intent.MatchFailedError
    ) -> dict[str, Any]:
        """Format a MatchFailedError into a concise, LLM-readable message."""
        constraints = getattr(err, "constraints", None)
        result = getattr(err, "result", None)

        parts = []

        # Extract the reason (e.g., DEVICE_CLASS, NAME)
        if result is not None:
            reason = getattr(result, "no_match_reason", None)
            if reason is not None:
                parts.append(f"Match failed: {reason.name}")

        # Extract what was being matched
        if constraints is not None:
            name = getattr(constraints, "name", None)
            if name:
                parts.append(f"target: {name}")
            domain = getattr(constraints, "domains", None)
            if domain:
                parts.append(f"domain: {domain}")
            device_classes = getattr(constraints, "device_classes", None)
            if device_classes:
                parts.append(f"device_class: {device_classes}")
            area_name = getattr(constraints, "area_name", None)
            if area_name:
                parts.append(f"area: {area_name}")

        return {"error": "; ".join(parts) if parts else str(err)}

    async def _execute_function_tool(
        self,
        chat_log: conversation.ChatLog,
        function_tool: dict[str, Any],
        tool_input: llm.ToolInput,
        llm_context: llm.LLMContext | None,
        exposed_entities: list[dict[str, Any]],
    ) -> conversation.ToolResultContent:
        """Execute a custom function or HA LLM API tool."""
        arguments: dict[str, Any] = tool_input.tool_args
        function_config = function_tool["function"]

        if function_config["type"] == "llm_api":
            # Execute via HA LLM API
            llm_api = chat_log.llm_api
            if llm_api is None:
                raise FunctionNotFound(tool_input.tool_name)
            tool_result: Any
            failed = False
            try:
                tool_result = await llm_api.async_call_tool(tool_input)
                # Home Assistant 2026.10+ wraps tool output in llm.ToolResult
                if hasattr(tool_result, "data"):
                    failed = bool(getattr(tool_result, "error", False))
                    tool_result = tool_result.data
            except intent.MatchFailedError as err:
                _LOGGER.warning(
                    "LLM API tool '%s' failed: %s", tool_input.tool_name, err
                )
                tool_result = self._format_match_failed_error(err)
            except Exception as err:
                _LOGGER.warning(
                    "LLM API tool '%s' failed: %s", tool_input.tool_name, err
                )
                tool_result = {"error": str(err)}
            return _make_tool_result_content(
                agent_id=self.entity_id,
                tool_call_id=tool_input.id,
                tool_name=tool_input.tool_name,
                error=failed,
                data={
                    "result": json.dumps(tool_result)
                    if isinstance(tool_result, dict)
                    else str(tool_result)
                },
            )

        function = get_function(function_config["type"])

        if self.should_run_in_background(arguments):
            # create a delayed function and execute in background
            function_config = self.get_delayed_function_config(
                function_config, arguments
            )
            function = get_function(function_config["type"])
            self.entry.async_create_task(
                self.hass,
                function.execute(
                    self.hass,
                    function_config,
                    arguments,
                    llm_context,
                    exposed_entities,
                ),
            )
            result = "Scheduled"
        else:
            result = await function.execute(
                self.hass, function_config, arguments, llm_context, exposed_entities
            )

        return _make_tool_result_content(
            agent_id=self.entity_id,
            tool_call_id=tool_input.id,
            tool_name=tool_input.tool_name,
            data={"result": str(result)},
        )

    def should_run_in_background(self, arguments: dict[str, Any]) -> bool:
        """Check if function needs delay."""
        return isinstance(arguments, dict) and arguments.get("delay") is not None

    def get_delayed_function_config(
        self, function_config: dict[str, Any], arguments: dict[str, Any]
    ) -> dict[str, Any]:
        """Execute function with delay."""
        # create a composite function with delay in script function
        return {
            "type": "composite",
            "sequence": [
                {
                    "type": "script",
                    "sequence": [{"delay": arguments["delay"]}],
                },
                function_config,
            ],
        }

    async def _truncate_message_history(self, chat_log: conversation.ChatLog) -> None:
        """Truncate message history based on strategy."""
        options = self.subentry.data
        strategy = options.get(
            CONF_CONTEXT_TRUNCATE_STRATEGY, DEFAULT_CONTEXT_TRUNCATE_STRATEGY
        )

        if strategy == "clear":
            # Keep only system prompt and last user message
            # This is handled by refreshing the LLM data
            _LOGGER.info("Context threshold exceeded, conversation history cleared")
            last_user_message_index = None
            messages = chat_log.content
            for i in reversed(range(len(messages))):
                if isinstance(messages[i], conversation.UserContent):
                    last_user_message_index = i
                    break

            if last_user_message_index is not None:
                del messages[1:last_user_message_index]

    def _get_function_tools(self) -> list[dict[str, Any]]:
        """Get custom functions configuration from subentry data."""
        try:
            from .exceptions import (
                FunctionLoadFailed,
                FunctionNotFound,
                InvalidFunction,
            )

            function_tools_config = self.subentry.data.get(CONF_FUNCTION_TOOLS)
            function_tools: list[dict[str, Any]] | None = (
                yaml.safe_load(function_tools_config)
                if function_tools_config
                else DEFAULT_CONF_FUNCTION_TOOLS
            )
            if function_tools:
                for function_tool in function_tools:
                    if isinstance(function_tool, dict) and "function" in function_tool:
                        function_config = function_tool["function"]
                        if (
                            isinstance(function_config, dict)
                            and "type" in function_config
                        ):
                            function = get_function(function_config["type"])
                            function_tool["function"] = function.validate_schema(
                                function_config
                            )

            return function_tools or []
        except (InvalidFunction, FunctionNotFound) as e:
            raise e
        except Exception as e:
            raise FunctionLoadFailed() from e

    def _convert_llm_api_tools(self, llm_api: llm.APIInstance) -> list[dict[str, Any]]:
        """Convert HA LLM API tools to function_tools format."""
        result: list[dict[str, Any]] = []
        for tool in llm_api.tools:
            schema = convert(
                tool.parameters,
                custom_serializer=llm_api.custom_serializer or llm.selector_serializer,
            )
            if not isinstance(schema, dict):
                _LOGGER.warning(
                    "Tool %s (api %s) has parameters voluptuous_openapi cannot convert"
                    " (%r); exposing it with a permissive empty schema",
                    tool.name,
                    llm_api.api.id,
                    schema,
                )
                schema = {"type": "object", "properties": {}, "required": []}
            _adjust_schema(schema)
            # Make nullable params optional for the LLM
            _make_nullable_optional(schema)
            result.append(
                {
                    "spec": {
                        "name": tool.name,
                        "description": tool.description or "",
                        "parameters": schema,
                    },
                    "function": {
                        "type": "llm_api",
                        "tool_name": tool.name,
                    },
                }
            )
        return result
