# Purpose: Mark src/streaming as the K2 package for the contract, CSV reader, fake broker, producer, and scorer shell.
# Inputs: None; this package exposes its modules directly and loads no Kafka client or real model.
# Outputs: None; it only registers the package for imports.
# How to run: Imported as src.streaming by tests/test_streaming_*.py.
# Used by: the K2 streaming tests and the later K3-K6 streaming rounds.
