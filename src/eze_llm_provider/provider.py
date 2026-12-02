"""The LLMProvider interface: the one contract every provider fits.

This is the Strategy pattern. A build is written against LLMProvider
only, so the provider behind it (Ollama, the fake, a hosted model later)
can be swapped without changing the build.

It is a Protocol, not a base class. Any class with these two async
methods fits, with no inheritance. That keeps adapters independent:
the fake does not need to import or extend anything Ollama-related.
"""

from collections.abc import Sequence
from typing import Protocol, runtime_checkable

from eze_llm_provider.types import ChatResult, EmbedResult, Message, ToolDefinition


# runtime_checkable allows isinstance(x, LLMProvider). Note what a reader
# might get wrong: at runtime it only checks that the method names exist,
# not their signatures. mypy is what checks the full signatures.
@runtime_checkable
class LLMProvider(Protocol):
    """A model provider that can chat and embed."""

    async def chat(
        self,
        messages: Sequence[Message],
        tools: Sequence[ToolDefinition] | None = None,
    ) -> ChatResult:
        """Send a conversation and get back text, tool calls, or both.

        Args:
            messages: The conversation so far, oldest first.
            tools: Tools the model may ask to call. None means no tools.

        Returns:
            The model's reply with usage numbers.

        Raises:
            ProviderError: Any provider failure, as one of its subclasses.
        """
        ...

    async def embed(self, texts: Sequence[str]) -> EmbedResult:
        """Turn each text into a vector.

        Args:
            texts: The texts to embed.

        Returns:
            One vector per text, in the same order, with usage numbers.

        Raises:
            ProviderError: Any provider failure, as one of its subclasses.
        """
        ...
