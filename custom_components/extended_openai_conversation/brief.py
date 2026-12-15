"""Use Assist's existing response audio override for accepted Echo controls."""

from functools import wraps
import inspect
import json
import logging
from pathlib import Path
import re

import voluptuous as vol

from homeassistant.components import conversation
from homeassistant.helpers import config_validation as cv, service
from homeassistant.helpers.storage import Store

from .const import DOMAIN

_LOGGER = logging.getLogger(__name__)
KEY = DOMAIN + ".brief_mode"
LEVELS = ("quiet", "normal", "loud")
COMMAND = re.compile(
    r"(?:(?:can|could|would) you )?(?:please )?"
    r"(?:(?:turn|switch|power|put) )?(?:(on|off) (.+)|(.+) (on|off))"
)
MIXED = re.compile(
    r"\b(?:then|also|tell|say|explain|ask|play|what|when|which|why|where|how|who|"
    r"is|are|does|did|if|unless|but|or|not|never|don|after|before|later|tomorrow|"
    r"minutes?|hours?|seconds?|timer|alarm|heating|thermostat|volume|music)\b"
)


class Acknowledgement(str):
    """Only trusted code creates this marker. The string is the display and speech fallback."""


def install_audio(processor):
    """Bridge the missing per-agent media override in the default Assist processor."""
    original = processor.text_to_speech
    if getattr(original, "_echo_brief", False):
        return
    if list(inspect.signature(original).parameters) != [
        "self",
        "tts_input",
        "override_media_path",
    ]:
        raise ValueError("Unsupported Assist speech signature")

    @wraps(original)
    async def speak(self, tts_input, override_media_path=None):
        if isinstance(tts_input, Acknowledgement):
            level = self.host.hass.data.get(KEY)
            if (
                level in LEVELS
                and override_media_path is None
                and not self._streamed_response_text
            ):
                override_media_path = Path(__file__).with_name(f"brief_{level}.mp3")
            tts_input = str(tts_input)
        await original(self, tts_input, override_media_path)

    speak._echo_brief = True
    processor.text_to_speech = speak


async def async_setup(hass):
    """Leave normal speech intact if Core changes the private processor interface."""
    try:
        from homeassistant.components.assist_pipeline.default_pipeline import (
            _DefaultPipelineProcessor,
        )

        store = Store(hass, 1, KEY)
        options = await store.async_load() or {"enabled": False, "volume": "normal"}
        assets = [Path(__file__).with_name(f"brief_{level}.mp3") for level in LEVELS]
        if not await hass.async_add_executor_job(
            lambda: all(p.is_file() for p in assets)
        ):
            raise ValueError("Missing Brief Mode audio")
        install_audio(_DefaultPipelineProcessor)

        async def configure(call):
            new = {**options, **call.data}
            await store.async_save(new)
            options.update(new)
            hass.data[KEY] = new["volume"] if new["enabled"] else None

        service.async_register_admin_service(
            hass,
            DOMAIN,
            "set_brief_mode",
            configure,
            schema=vol.Schema(
                {
                    vol.Required("enabled"): cv.boolean,
                    vol.Optional("volume"): vol.In(LEVELS),
                }
            ),
        )
        hass.data[KEY] = options["volume"] if options["enabled"] else None
    except Exception:
        _LOGGER.exception("Brief Mode unavailable, keeping spoken responses")


def _command(text):
    words = " ".join(re.findall(r"\w+|%", text.casefold()))
    words = words.removeprefix("alexa ").removeprefix("please ").removesuffix(" please")
    if MIXED.search(words) or re.search(r"[.!?;]\s*\w", text):
        return None
    match = re.fullmatch(
        r"(?:set|dim|brighten|turn) (.+?) (?:to|at) (\d{1,3}) (?:%|percent)", words
    )
    if match and " and " not in words and int(match[2]) <= 100:
        return [("off" if int(match[2]) == 0 else "on", int(match[2]))]
    commands = []
    for part in words.split(" and "):
        match = COMMAND.fullmatch(part)
        if not match:
            return None
        target = match[2] or match[3]
        if re.search(
            r"\b(?:on|off|turn|switching|could|would|can|you|please|set|read|give)\b",
            target,
        ):
            return None
        commands.append((match[1] or match[4], None))
    return commands


def _accepted(call, raw, action, brightness):
    name = call.tool_name.split("__")[-1]
    args = call.tool_args
    if (
        name == "execute_services"
        and raw == "[{'success': True}]"
        and brightness is None
    ):
        if set(args) != {"list"} or len(args["list"]) != 1:
            return None
        item = args["list"][0]
        if item["domain"] != "switch" or item["service"] != "turn_" + action:
            return None
        data = item["service_data"]
        if set(data) != {"entity_id"}:
            return None
        target = data["entity_id"]
        if isinstance(target, list) and len(target) == 1:
            target = target[0]
        return (
            target if isinstance(target, str) and target.startswith("switch.") else None
        )
    data = json.loads(raw)
    if not isinstance(data, dict) or any(
        k in data for k in ("error", "failed", "errors")
    ):
        return None
    if name in ("echo_power", "echo_lights"):
        if data.get("status") != "request_accepted" or data.get("service") not in (
            "turn_" + action,
            "automation.trigger",
        ):
            return None
        if (
            args.get("action", action) != action
            or args.get("brightness_pct") != brightness
        ):
            return None
        return data["entity_id"]
    if (
        name == "HassTurn" + action.title()
        and brightness is None
        and data.get("response_type") == "action_done"
    ):
        result = data["data"]
        if result["failed"] == [] and len(result["success"]) == 1:
            return result["success"][0]["id"]
    return None


def confirmation(hass, chat_log, context, calls, results):
    """Only the first complete batch can qualify. No previous text, retries or missing actions."""
    if not hass.data.get(KEY) or not context or not context.device_id or not calls:
        return None
    try:
        runtime = hass.data.get("echo_experience")
        if not runtime or not runtime.profile_for_device(context.device_id):
            return None
        prior = chat_log.content[: -len(results)]
        if (
            len(prior) < 2
            or prior[-2].role != "user"
            or prior[-1].role != "assistant"
            or prior[-1].content
        ):
            return None
        commands = _command(prior[-2].content)
        if not commands or len(commands) != len(calls) or len(results) != len(calls):
            return None
        labels = {}
        for call, result, (action, brightness) in zip(
            calls, results, commands, strict=True
        ):
            if result.tool_call_id != call.id or result.result.error:
                return None
            entity = _accepted(call, result.result.data["result"], action, brightness)
            if not isinstance(entity, str) or entity in labels:
                return None
            state = hass.states.get(entity)
            if state is None or state.state in ("unknown", "unavailable"):
                return None
            if entity.startswith("switch."):
                if state.attributes.get("device_class") != "outlet" and not re.search(
                    r"\b(?:plug|socket|outlet)\b", entity.replace("_", " ")
                ):
                    return None
            elif not entity.startswith("light.") and not (
                entity.startswith("media_player.")
                and state.attributes.get("device_class") == "tv"
            ):
                return None
            value = action if brightness is None else f"{brightness}%"
            labels[entity] = f"{state.name} {value}"
        return conversation.AssistantContent(
            agent_id=prior[-1].agent_id,
            content=Acknowledgement(", ".join(labels.values()) + "."),
        )
    except Exception:
        _LOGGER.debug("Unrecognised Echo result, keeping normal speech", exc_info=True)
        return None
