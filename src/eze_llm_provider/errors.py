"""Errors a build can catch from any provider.

Every provider turns its own low-level failures (HTTP errors, socket
timeouts, bad JSON) into one of these, so a build never needs to know
which provider or HTTP library is underneath.

Each error says whether it is worth retrying. The Retry wrapper reads
that flag instead of guessing from the error message.
"""


class ProviderError(Exception):
    """Base class for every provider failure.

    Catch this when any model failure should be handled the same way,
    for example by marking one part of a card as "Unknown".
    """

    # Class level default. Subclasses override it. Reading it from the
    # class (not passing it in) means a raiser can never forget to set it.
    retryable: bool = False


class ProviderTimeout(ProviderError):
    """The provider did not answer within the configured timeout.

    Worth retrying: a busy local model often answers on the next try.
    """

    retryable = True


class ProviderUnavailable(ProviderError):
    """The provider could not be reached or returned a server error (5xx).

    Worth retrying: the server may be restarting or briefly overloaded.
    """

    retryable = True


class ProviderResponseError(ProviderError):
    """The provider answered, but the answer was unusable.

    Examples: a 4xx error, malformed JSON, or a reply missing required
    fields. Not worth retrying: the same request usually fails the same way.
    """

    retryable = False
