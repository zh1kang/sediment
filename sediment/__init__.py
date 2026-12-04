"""sediment: learned memory consolidation under long-horizon distribution shifts."""

# The protocol this code runs. Configurations of ORIGINAL_PROTOCOL_VERSION still load
# so that runs produced under it can be reported; they cannot be run or frozen.
PROTOCOL_VERSION = "1.1.0"
ORIGINAL_PROTOCOL_VERSION = "1.0.0"
SUPPORTED_PROTOCOL_VERSIONS: tuple[str, ...] = (ORIGINAL_PROTOCOL_VERSION, PROTOCOL_VERSION)
SCHEMA_VERSION = "1.0.0"

__version__ = "1.0.0"
