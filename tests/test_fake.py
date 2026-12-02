"""Tests for the LLMProvider interface and the FakeProvider.

The fake is what every Agent Build uses in its tests, so its behavior
must be exact and predictable. These tests call the async methods with
asyncio.run, which needs no extra test plugin.
"""

import asyncio

import pytest

from eze_llm_provider.errors import ProviderTimeout
from eze_llm_provider.fake import FakeProvider, FakeScriptExhausted
from eze_llm_provider.provider import LLMProvider
from eze_llm_provider.types import ChatResult, EmbedResult, Message, ToolDefinition

USER_HELLO = [Message(role="user", content="hello")]


def _reply(text: str) -> ChatResult:
    """Build a ChatResult with made-up usage numbers, for scripts."""
    return ChatResult(text=text, model="fake", input_tokens=3, output_tokens=2, latency_ms=1.0)


def test_chat_returns_scripted_replies_in_order() -> None:
    """Each chat call pops the next scripted reply.

    Protects build tests that script a whole conversation, such as an
    agent loop that searches first and answers second.
    """
    fake = FakeProvider(chat_script=[_reply("first"), _reply("second")])

    first = asyncio.run(fake.chat(USER_HELLO))
    second = asyncio.run(fake.chat(USER_HELLO))

    assert first.text == "first"
    assert second.text == "second"


def test_plain_string_in_script_becomes_text_reply() -> None:
    """A plain string in the script is turned into a text ChatResult.

    Protects test readability: most scripts are just a few strings, and
    writing usage numbers for each one would bury what the test is about.
    """
    fake = FakeProvider(chat_script=["a glowing lizard"])

    result = asyncio.run(fake.chat(USER_HELLO))

    assert result.text == "a glowing lizard"
    assert result.model == "fake"


def test_scripted_error_is_raised_on_its_turn() -> None:
    """An error in the script is raised instead of returned, on its turn.

    Protects failure-path tests: a build can prove it handles a timeout
    on the second call while the first call still succeeds.
    """
    fake = FakeProvider(chat_script=["ok", ProviderTimeout("too slow")])

    assert asyncio.run(fake.chat(USER_HELLO)).text == "ok"
    with pytest.raises(ProviderTimeout):
        asyncio.run(fake.chat(USER_HELLO))


def test_call_log_records_what_was_sent() -> None:
    """The fake records the messages and tools of every call.

    Protects build tests that must check what was sent to the model,
    for example that the 3 neighbor creatures were included in the prompt.
    """
    tool = ToolDefinition(name="search", description="Search.", parameters={"type": "object"})
    fake = FakeProvider(chat_script=["ok"])

    asyncio.run(fake.chat(USER_HELLO, tools=[tool]))

    assert len(fake.calls) == 1
    assert fake.calls[0].messages == USER_HELLO
    assert fake.calls[0].tools == [tool]


def test_embed_returns_scripted_result_and_is_logged() -> None:
    """Embed calls use their own script and are logged with their texts.

    Protects vector store tests, which script embeddings separately from
    chat replies.
    """
    vectors = EmbedResult(vectors=[[0.1, 0.2]], model="fake", input_tokens=2, latency_ms=1.0)
    fake = FakeProvider(embed_script=[vectors])

    result = asyncio.run(fake.embed(["lava salamander"]))

    assert result == vectors
    assert fake.calls[0].texts == ["lava salamander"]


def test_running_past_the_script_fails_clearly() -> None:
    """A call with nothing left in the script fails with a clear message.

    Protects against a silent empty reply that lets a broken test pass:
    if a build makes one more call than the test expected, we want to know.
    """
    fake = FakeProvider(chat_script=["only one"])
    asyncio.run(fake.chat(USER_HELLO))

    with pytest.raises(FakeScriptExhausted, match="chat"):
        asyncio.run(fake.chat(USER_HELLO))


def test_fake_provider_fits_the_llm_provider_contract() -> None:
    """A FakeProvider can be used anywhere an LLMProvider is expected.

    Protects the Strategy pattern: mypy checks the assignment below at
    type-check time, and isinstance checks it at runtime.
    """
    provider: LLMProvider = FakeProvider()

    assert isinstance(provider, LLMProvider)


def test_scripted_embed_error_is_raised() -> None:
    """An error in the embed script is raised, just like in chat.

    Protects vector store tests that prove a failed embedding is handled,
    for example by skipping retrieval instead of crashing the run.
    """
    fake = FakeProvider(embed_script=[ProviderTimeout("embedding too slow")])

    with pytest.raises(ProviderTimeout):
        asyncio.run(fake.embed(["lava salamander"]))
