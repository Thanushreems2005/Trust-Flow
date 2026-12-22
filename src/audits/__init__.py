# Purpose: Mark src/audits as the package for the frozen trust-audit implementation.
# Inputs: None; importing this package reads no data, model, artifact, or score archive.
# Outputs: None; it only registers the package so tests and A3 can import src.audits modules.
# How to run: Imported automatically by tests.test_trust_audit_core and the A3 audit runner.
# Used by: A2a pure-helper tests, the A3 trust-audit runner, and A4 reporting scripts.
