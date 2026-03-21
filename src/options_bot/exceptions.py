"""Custom exception hierarchy for the options bot."""


class OptionsBotError(Exception):
    """Base exception for all bot errors."""


class ConfigError(OptionsBotError):
    """Configuration is missing or invalid."""


class DataFetchError(OptionsBotError):
    """Failed to retrieve data from Alpaca or other source."""


class InsufficientDataError(OptionsBotError):
    """Not enough historical data for the requested calculation."""


class PricingError(OptionsBotError):
    """Options pricing calculation failed (e.g., IV solver diverged)."""


class RiskLimitError(OptionsBotError):
    """A risk limit has been breached."""


class ExecutionError(OptionsBotError):
    """Order submission or fill tracking failed."""
