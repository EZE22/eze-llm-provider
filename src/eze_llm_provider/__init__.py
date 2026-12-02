"""eze-llm-provider: one interface for talking to model providers.

Every Agent Build imports this package instead of calling a provider
directly, so timeouts, retries and test fakes work the same everywhere.
"""

__version__ = "0.1.0"
