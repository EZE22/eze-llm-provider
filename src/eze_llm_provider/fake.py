"""A scripted fake provider for tests. It never calls a real model.

Every Agent Build tests with this fake, so all builds test the same way.
A test gives the fake a script up front: the replies to return, or the
errors to raise, in order. Each call takes the next item. The fake also
records every call, so a test can check exactly what the build sent.
"""

from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal

from eze_llm_provider.errors import ProviderError
from eze_llm_provider.types import ChatResult, EmbedResult, Message, ToolDefinition

# The model name the fake reports, so a test can tell fake results apart.
FAKE_MODEL = "fake"

# What a chat script may contain. A plain string is shorthand for a text
# reply; an error is raised instead of returned.
ChatScriptItem = str | ChatResult | ProviderError
EmbedScriptItem = EmbedResult | ProviderError


class FakeScriptExhausted(AssertionError):
    """A call was made after the script ran out.

    It is an AssertionError on purpose: it means the test's expectations
    were wrong (the build made more calls than scripted), not that a
    provider failed. That is why it is not a ProviderError, so build code
    that catches ProviderError cannot swallow it and hide the mistake.
    """


@dataclass(frozen=True)
class FakeCall:
    """A record of one call made to the fake."""

    kind: Literal["chat", "embed"]
    messages: list[Message] = field(default_factory=list)
    tools: list[ToolDefinition] = field(default_factory=list)
    texts: list[str] = field(default_factory=list)


def _pop_next[T](script: deque[T], kind: str) -> T:
    """Take the next scripted item, or fail clearly if none are left."""
    if not script:
        message = f"FakeProvider {kind} script is empty: the test expected fewer calls"
        raise FakeScriptExhausted(message)
    return script.popleft()


class FakeProvider:
    """An LLMProvider that returns scripted replies and records calls.

    Example:
        fake = FakeProvider(chat_script=["first reply", ProviderTimeout("slow")])
    """

    def __init__(
        self,
        chat_script: Sequence[ChatScriptItem] = (),
        embed_script: Sequence[EmbedScriptItem] = (),
    ) -> None:
        """Create a fake with separate scripts for chat and embed.

        Args:
            chat_script: Replies or errors for chat(), used in order.
            embed_script: Results or errors for embed(), used in order.
        """
        # A deque pops from the front cheaply, and copying here means the
        # test's own list is never changed by the fake.
        self._chat_script: deque[ChatScriptItem] = deque(chat_script)
        self._embed_script: deque[EmbedScriptItem] = deque(embed_script)
        self.calls: list[FakeCall] = []

    async def chat(
        self,
        messages: Sequence[Message],
        tools: Sequence[ToolDefinition] | None = None,
    ) -> ChatResult:
        """Record the call, then return or raise the next scripted item.

        Args:
            messages: The conversation sent by the caller.
            tools: Tools offered by the caller, if any.

        Returns:
            The next scripted reply.

        Raises:
            ProviderError: When the next scripted item is an error.
            FakeScriptExhausted: When the chat script is empty.
        """
        # Record first, so the log shows the call even if it then raises.
        self.calls.append(FakeCall(kind="chat", messages=list(messages), tools=list(tools or [])))
        item = _pop_next(self._chat_script, "chat")
        if isinstance(item, ProviderError):
            raise item
        if isinstance(item, str):
            return ChatResult(
                text=item, model=FAKE_MODEL, input_tokens=0, output_tokens=0, latency_ms=0.0
            )
        return item

    async def embed(self, texts: Sequence[str]) -> EmbedResult:
        """Record the call, then return or raise the next scripted item.

        Args:
            texts: The texts sent by the caller.

        Returns:
            The next scripted embed result.

        Raises:
            ProviderError: When the next scripted item is an error.
            FakeScriptExhausted: When the embed script is empty.
        """
        self.calls.append(FakeCall(kind="embed", texts=list(texts)))
        item = _pop_next(self._embed_script, "embed")
        if isinstance(item, ProviderError):
            raise item
        return item
