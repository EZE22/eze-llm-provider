"""Data types that go into and come out of every provider.

These are Pydantic models, so bad data fails loudly at the boundary
instead of travelling deeper into a build. All of them are frozen
(read-only after creation), so a result cannot be changed by accident
after a provider returns it.
"""

from typing import Any, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

# The four roles every chat provider understands. A Literal type means a
# typo like "assitant" fails validation instead of reaching the provider.
Role = Literal["system", "user", "assistant", "tool"]


class Message(BaseModel):
    """One message in a conversation sent to a chat model."""

    model_config = ConfigDict(frozen=True)

    role: Role
    content: str


class ToolDefinition(BaseModel):
    """A tool the model may ask to call, described for the model.

    `parameters` is a JSON schema for the tool's input. The model reads it
    to know what arguments to send. It is not a promise that the model
    will send valid arguments: builds must still check them.
    """

    model_config = ConfigDict(frozen=True)

    name: str
    description: str
    parameters: dict[str, Any]


class ToolCall(BaseModel):
    """A request from the model to call one tool.

    `arguments` must already be a parsed dict. Adapters parse the model's
    raw text and fail with ProviderResponseError if it is not valid, so a
    build never receives an unparsed string.
    """

    model_config = ConfigDict(frozen=True)

    id: str
    name: str
    arguments: dict[str, Any]


class ChatResult(BaseModel):
    """What a chat call returns: text, tool calls, or both, plus usage.

    Usage (model, tokens, latency) is always present so every build can
    track run metrics the same way.
    """

    model_config = ConfigDict(frozen=True)

    text: str | None = None
    tool_calls: list[ToolCall] = Field(default_factory=list)
    model: str
    input_tokens: int = Field(ge=0)
    output_tokens: int = Field(ge=0)
    latency_ms: float = Field(ge=0)

    @model_validator(mode="after")
    def _require_text_or_tool_calls(self) -> Self:
        """Reject a reply that contains nothing a build can use.

        An empty string counts as no text: a model that answers with
        nothing has failed, even if the HTTP call succeeded.
        """
        if not self.text and not self.tool_calls:
            raise ValueError("ChatResult needs text or at least one tool call")
        return self


class EmbedResult(BaseModel):
    """What an embed call returns: one vector per input text, plus usage."""

    model_config = ConfigDict(frozen=True)

    vectors: list[list[float]]
    model: str
    input_tokens: int = Field(ge=0)
    latency_ms: float = Field(ge=0)
