"""Brief Mode tests using HA tool results and the actual Assist speech method."""

from dataclasses import replace
import json
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, MagicMock

import orjson
import pytest

from custom_components.extended_openai_conversation import brief
from custom_components.extended_openai_conversation.entity import (
    ExtendedOpenAIBaseLLMEntity as Agent,
)
from homeassistant.components import conversation
from homeassistant.helpers import llm

AGENT = "conversation.echo_home"
OK = dict(
    status="request_accepted", entity_id="light.kitchen", service="automation.trigger"
)


def setup(text="Turn off the kitchen lights.", name="echo_power", args=None, data=None):
    hass = MagicMock()
    hass.data = {brief.KEY: "normal", "echo_experience": MagicMock()}
    hass.states.get.return_value = NS(state="off", name="Kitchen lights", attributes={})
    ctx = NS(device_id="dot")
    call = llm.ToolInput(tool_name=name, tool_args=args or {}, external=True)
    log = NS(
        content=[
            conversation.UserContent(content=text),
            conversation.AssistantContent(agent_id=AGENT, tool_calls=[call]),
        ]
    )
    result = conversation.ToolResultContent(
        agent_id=AGENT,
        tool_name=name,
        tool_call_id=call.id,
        result=llm.ToolResult(
            data={"result": json.dumps(data if data is not None else OK)}
        ),
    )
    log.content.append(result)
    return hass, log, ctx, [call], [result]


@pytest.mark.parametrize(
    "text",
    [
        "What's on?",
        "Turn off lights and tell me a joke",
        "Turn off the lights and what's the time?",
        "Turn off the lights then play music",
        "Is the light off?",
        "Do not turn off the lights",
        "Turn off the light in ten minutes",
        "Turn off lights and turn on the TV",
        "Lights off. Read a story",
        "Turn on the heating",
        "Switch off the TV and explain HDR",
    ],
)
def test_keep_speech(text):
    assert brief.confirmation(*setup(text)) is None


@pytest.mark.parametrize(
    "data",
    [
        {},
        {"error": "bad"},
        {**OK, "status": "failed"},
        {**OK, "failed": ["a"]},
        {**OK, "entity_id": "climate.heating"},
        {**OK, "service": "turn_on"},
    ],
)
def test_failed(data):
    assert brief.confirmation(*setup(data=data)) is None


def test_controls():
    for text in (
        "lights off",
        "Please switch off the light",
        "Alexa, turn the kitchen lights off please!",
        "Can you turn off the lights?",
    ):
        assert brief.confirmation(*setup(text)).content == "Kitchen lights off."
    assert (
        brief.confirmation(
            *setup(
                "Set the lights to 50%",
                "echo_lights",
                {"action": "on", "brightness_pct": 50},
            )
        ).content
        == "Kitchen lights 50%."
    )
    args = setup(
        "turn on the lounge TV",
        data={**OK, "entity_id": "media_player.tv", "service": "turn_on"},
    )
    args[0].states.get.return_value = NS(
        state="off", name="Lounge TV", attributes={"device_class": "tv"}
    )
    assert brief.confirmation(*args).content == "Lounge TV on."
    args = setup(
        "turn on the plug",
        "execute_services",
        {
            "list": [
                {
                    "domain": "switch",
                    "service": "turn_on",
                    "service_data": {"entity_id": ["switch.kitchen_plug"]},
                }
            ]
        },
    )
    args[4][0].result.data["result"] = "[{'success': True}]"
    assert brief.confirmation(*args)
    args[4][0].result.data["result"] = "Scheduled"
    assert brief.confirmation(*args) is None


def test_batch():
    hass, log, ctx, calls, results = setup("lights off and lamp on")
    _, _, _, more, extra = setup(
        data={**OK, "entity_id": "light.lamp", "service": "turn_on"}
    )
    calls.extend(more)
    results.extend(extra)
    log.content.extend(extra)
    assert brief.confirmation(hass, log, ctx, calls, results)
    extra[0].result.error = True
    assert brief.confirmation(hass, log, ctx, calls, results) is None


def test_no_leaks():
    args = setup()
    hass, log, ctx, _calls, _results = args
    log.content[-2] = replace(log.content[-2], content="I'm starting.")
    assert brief.confirmation(*args) is None
    log.content[-2] = replace(log.content[-2], content=None)
    hass.states.get.return_value.state = "unavailable"
    assert brief.confirmation(*args) is None
    hass.states.get.return_value.state = "off"
    ctx.device_id = None
    assert brief.confirmation(*args) is None
    ctx.device_id = "show"
    assert brief.confirmation(*args)
    hass.data[brief.KEY] = None
    assert brief.confirmation(*args) is None


async def test_early_reply():
    hass, log, ctx, _calls, _results = setup()
    log.content.pop()
    tool = log.content.pop()

    async def stream(*args):
        log.content.append(tool)
        yield tool

    log.async_add_delta_content_stream = stream
    log.async_add_assistant_content_without_tools = log.content.append
    log.unresponded_tool_results = True
    log.llm_api = NS(async_call_tool=AsyncMock(return_value=llm.ToolResult(data=OK)))
    agent = MagicMock(hass=hass, entity_id=AGENT)
    agent.subentry.data = {}
    create = agent._client.chat.completions.create = AsyncMock()
    agent._execute_function_tool = lambda *args: Agent._execute_function_tool(
        agent, *args
    )
    await Agent._async_handle_chat_log(
        agent,
        log,
        [{"spec": {"name": "echo_power"}, "function": {"type": "llm_api"}}],
        [],
        ctx,
    )
    create.assert_awaited_once()
    assert isinstance(log.content[-1].content, brief.Acknowledgement)
    assert (
        orjson.loads(orjson.dumps(log.content[-1].as_dict()))["content"]
        == "Kitchen lights off."
    )


async def test_assist(monkeypatch):
    processor = pytest.importorskip(
        "homeassistant.components.assist_pipeline.default_pipeline"
    )._DefaultPipelineProcessor
    monkeypatch.setattr(processor, "text_to_speech", processor.text_to_speech)
    brief.install_audio(processor)
    brief.install_audio(processor)
    obj = MagicMock()
    obj.host.hass.data = {brief.KEY: "normal"}
    obj._streamed_response_text = False
    label = brief.confirmation(*setup()).content
    await processor.text_to_speech(obj, label)
    obj.tts_stream.async_set_message.assert_not_called()
    path = obj.tts_stream.async_override_result.call_args.args[0]
    assert path.is_file() and path.name == "brief_normal.mp3"
    await processor.text_to_speech(obj, str(label))
    obj.tts_stream.async_set_message.assert_called_once_with(str(label))
    obj._streamed_response_text = True
    await processor.text_to_speech(obj, label)
    obj.tts_stream.async_override_result.assert_called_once()


async def test_settings(monkeypatch):
    processor = pytest.importorskip(
        "homeassistant.components.assist_pipeline.default_pipeline"
    )._DefaultPipelineProcessor
    monkeypatch.setattr(processor, "text_to_speech", processor.text_to_speech)
    hass = MagicMock()
    hass.data = {}
    hass.async_add_executor_job = AsyncMock(return_value=True)
    store = MagicMock()
    store.async_load = AsyncMock(return_value=None)
    store.async_save = AsyncMock()
    monkeypatch.setattr(brief, "Store", lambda *args: store)
    register = MagicMock()
    monkeypatch.setattr(brief.service, "async_register_admin_service", register)
    await brief.async_setup(hass)
    assert hass.data[brief.KEY] is None
    configure = register.call_args.args[3]
    await configure(NS(data=dict(enabled=True, volume="quiet")))
    assert hass.data[brief.KEY] == "quiet"
    await configure(NS(data=dict(enabled=False)))
    assert hass.data[brief.KEY] is None
    store.async_save.assert_awaited_with(dict(enabled=False, volume="quiet"))
