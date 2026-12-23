# Purpose: Mark src/api as the package for the A13a FastAPI scoring service and its one-shot hold-cut derivation step.
# Inputs: None; importing this package register-only behavior loads no data, model, configuration, or web dependency.
# Outputs: None; it only exposes the package for imports by tests and src.api modules.
# How to run: Imported as src.api by tests/test_api_hold_cut.py and later tests/test_api_service.py.
# Used by: the A13a0 hold-cut derivation module and the A13a scoring service modules.
