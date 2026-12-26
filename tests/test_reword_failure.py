"""Homelab: a failed action is reported as "Something went wrong."."""

import pytest

from custom_components.extended_openai_conversation.entity import _reword_failure


async def _run(*deltas):
    async def stream():
        for delta in deltas:
            yield delta

    return [d async for d in _reword_failure(stream())]


async def _text(*parts):
    out = await _run({"role": "assistant"}, *({"content": p} for p in parts))
    assert out[0] == {"role": "assistant"}
    return "".join(d["content"] for d in out[1:])


@pytest.mark.parametrize(
    ("said", "spoken"),
    [
        ("The action failed.", "Something went wrong."),
        ("That action failed.", "Something went wrong."),
        (
            "The action failed. Say which TV, like the Study TV.",
            "Something went wrong. Say which TV, like the Study TV.",
        ),
        # Left alone: a reason in the same sentence, other text, the words later on.
        ("The action failed because the speaker is unavailable.", None),
        ("The kitchen light is on.", None),
        ("The action", None),
        ("OK.", None),
        ("I tried. The action failed.", None),
    ],
)
async def test_wording_however_the_text_is_split(said, spoken) -> None:
    spoken = spoken or said
    assert await _text(said) == spoken
    assert await _text(*said) == spoken
    for i in range(1, len(said)):
        assert await _text(said[:i], said[i:]) == spoken


async def test_other_text_is_not_held_back() -> None:
    out = await _run({"content": "The"}, {"content": " kitchen"}, {"content": " is"})
    assert out == [{"content": "The kitchen"}, {"content": " is"}]


async def test_tool_calls_pass_and_follow_any_held_text() -> None:
    calls = {"tool_calls": ["call"]}
    assert await _run({"role": "assistant"}, calls) == [{"role": "assistant"}, calls]
    assert await _run({"content": "The act"}, calls) == [{"content": "The act"}, calls]


async def test_an_error_in_the_stream_still_reaches_the_caller() -> None:
    async def broken():
        yield {"content": "The"}
        raise ValueError("stopped")

    with pytest.raises(ValueError, match="stopped"):
        [d async for d in _reword_failure(broken())]
