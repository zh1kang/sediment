"""sediment: learned memory consolidation under long-horizon distribution shifts."""

# The protocol this code runs. Configurations of ORIGINAL_PROTOCOL_VERSION still load
# so that runs produced under it can be reported; they cannot be run or frozen.
PROTOCOL_VERSION = "1.1.0"
ORIGINAL_PROTOCOL_VERSION = "1.0.0"
# Protocol 2.0.0 (amendment 2.0.0) is the load-sweep protocol. Its registered
# configuration names the amendment and uses its own schema and pipeline
# (``sediment.protocol2``). An ``ExperimentConfig`` of version 2.0.0 has no amendment: it
# is a development configuration that may only train and tune on development namespaces,
# and it cannot be run, frozen or reported as a confirmatory protocol.
PROTOCOL_2_VERSION = "2.0.0"
DEVELOPMENT_PROTOCOL_VERSION = PROTOCOL_2_VERSION
SUPPORTED_PROTOCOL_VERSIONS: tuple[str, ...] = (ORIGINAL_PROTOCOL_VERSION, PROTOCOL_VERSION, DEVELOPMENT_PROTOCOL_VERSION)
SCHEMA_VERSION = "1.0.0"

__version__ = "1.0.0"
