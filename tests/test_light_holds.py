"""Exercise the Echo Home route without contacting a model or a device."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from custom_components.extended_openai_conversation.conversation import (
    ExtendedOpenAIAgentEntity,
)


@pytest.mark.asyncio
async def test_kitchen_hold_spoken_and_logged():
    answer = "Kitchen lights are staying on until cancelled."
    voice = AsyncMock(return_value=answer)
    agent = MagicMock(entity_id="conversation.echo_home")
    agent.hass.data = {
        "echo_experience": SimpleNamespace(holds=SimpleNamespace(voice=voice))
    }
    request = SimpleNamespace(
        text="Keep the kitchen lights on",
        device_id="kitchen",
        language="en",
    )
    log = MagicMock(conversation_id="kitchen-test")
    result = await ExtendedOpenAIAgentEntity._async_handle_message(agent, request, log)
    voice.assert_awaited_once_with(request)
    assert result.response.speech["plain"]["speech"] == answer
    assert result.conversation_id == log.conversation_id
    logged = log.async_add_assistant_content_without_tools.call_args.args[0]
    assert logged.content == answer
