# Purpose: Implement toy-number and path/hash guard helpers for the frozen trust-audit protocol (sections 2, 5, 6, 7, and 11.4) plus A6 v2 and A7b declared output paths.
# Inputs: In-memory labels, timestamps, step numbers, path strings, hash dictionaries, and caller-supplied temp/frozen file paths only; no data, model, artifact, or .npz I/O occurs during A2b tests.
# Outputs: Permuted arrays, window label strings, None or ValueError guards, SHA-256 hex digests, and PASS/FAIL/INCONCLUSIVE hash statuses.
# How to run: .venv\Scripts\python.exe -m unittest tests.test_trust_audit_guards -v
# Used by: A3's trust-audit data runner after the A2b toy/tempfile tests pass; A3 remains responsible for all real-input reads and the single run.

# Use hashlib to compute the section 6 SHA-256 digests from bytes only.
import hashlib  # Standard-library hash implementation.
# Use posixpath for separator/case-normalised relative path comparisons independent of host OS.
import posixpath  # Standard-library POSIX path normalizer.
# Use numpy for the section 2 seed-2026 label permutation contract.
import numpy as np  # Standard repository numeric dependency.

# Freeze the single section 5 allowed .npz path in lowercase after slash normalisation.
_ALLOWED_NPZ = "artifacts/policy_study/validation_scores_model_a_xgboost.npz"  # Only validation-only reference archive.
# Freeze the six section 7, A6 v2, and A7b allowed committed output paths in lowercase after slash normalisation.
_ALLOWED_OUTPUTS = {  # Exact permitted run-output paths.
    "docs/trust-audit-results.md",  # Human-readable v1 results document.
    "docs/trust-audit-raw.json",  # Aggregate v1 raw JSON run record.
    "docs/trust-audit-v2.md",  # Human-readable A6 v2 results document.
    "docs/trust-audit-v2-raw.json",  # Aggregate A6 v2 raw JSON run record.
    "docs/trust-audit-null.md",  # Human-readable A7b null-scorer results document.
    "docs/trust-audit-null-raw.json",  # Aggregate A7b null-scorer raw JSON run record.
}  # Finish the allowed-output set.


# Permute labels with the frozen seed exactly as section 2 Audit 1a requires.
def shuffled_labels(y, seed=2026):  # Return a new permuted array without mutating y.
    # Build a fresh generator and permute a copy so the caller's labels stay untouched.
    return np.random.default_rng(seed).permutation(y)  # Section 2 seed-2026 label shuffle.


# Assign the section 2 IEEE-CIS timestamp windows without using the hour bucket alone.
def ieee_window(transaction_dt):  # Return train, validation, test, or unassigned.
    # Window must come from timestamp, never step alone.
    # Check the inclusive train timestamp interval first.
    if 86400 <= transaction_dt <= 11093712:  # Frozen train bounds including both endpoints.
        return "train"  # Train window.
    # Check the validation interval that is exclusive at the train endpoint and inclusive at its endpoint.
    if 11093712 < transaction_dt <= 13452421:  # Frozen validation bounds.
        return "validation"  # Validation window.
    # Check the test interval strictly above the validation endpoint.
    if transaction_dt > 13452421:  # Frozen test bound.
        return "test"  # Test window.
    # Anything earlier than the train start has no assigned window.
    return "unassigned"  # Unassigned timestamp.


# Assign the section 2 Model A and Model B step windows without reading any rows.
def model_window(model, step):  # Return a frozen window name or unassigned.
    # Handle Model A's frozen train, validation, and test step ranges.
    if model == "Model A":  # Model A step map.
        # Model A train covers steps 1 through 500 inclusively.
        if 1 <= step <= 500:  # Inclusive train bounds.
            return "train"  # Model A train window.
        # Model A validation covers steps 501 through 620 inclusively.
        if 501 <= step <= 620:  # Inclusive validation bounds.
            return "validation"  # Model A validation window.
        # Model A test covers steps 621 through 743 inclusively.
        if 621 <= step <= 743:  # Inclusive test bounds.
            return "test"  # Model A test window.
        # Any Model A step outside those ranges is unassigned.
        return "unassigned"  # Out-of-range Model A step.
    # Handle Model B's frozen history, train, and test step ranges.
    if model == "Model B":  # Model B step map.
        # Model B history covers steps 1 through 720 inclusively.
        if 1 <= step <= 720:  # Inclusive history bounds.
            return "history"  # Model B history window.
        # Model B train covers steps 721 through 1056 inclusively.
        if 721 <= step <= 1056:  # Inclusive train bounds.
            return "train"  # Model B train window.
        # Model B test covers steps 1057 through 1560 inclusively.
        if 1057 <= step <= 1560:  # Inclusive test bounds.
            return "test"  # Model B test window.
        # Any Model B step outside those ranges is unassigned.
        return "unassigned"  # Out-of-range Model B step.
    # Unknown model names have no frozen step map.
    return "unassigned"  # Unknown model.


# Refuse any row collection that declares a test-window label.
def assert_no_test_rows(window_labels):  # Raise ValueError on any exact "test" label.
    # Scan every supplied label without opening any data source.
    for label in window_labels:  # Check each window label.
        # Section 5 forbids audit processing of test rows or test labels.
        if label == "test":  # Detect the forbidden test label.
            raise ValueError("test rows are forbidden in trust audits")  # Stop on test-window access.
    # Return None when all labels are non-test.
    return None  # Clean label collection passes.


# Normalise a relative path string and reject traversal or absolute paths before allowlist checks.
def _normalise_relative_path(path):  # Return a lowercase slash-normalised relative path.
    # Convert Windows separators to POSIX separators so comparisons are host-independent.
    text = str(path).replace("\\", "/")  # Normalise slashes.
    # Reject absolute POSIX paths, UNC paths, and Windows drive-qualified paths.
    if text.startswith("/") or (len(text) >= 2 and text[1] == ":"):  # Absolute-path check.
        raise ValueError(f"absolute path is not permitted: {path}")  # Reject absolute paths.
    # Split into path components while dropping empty separators.
    parts = [part for part in text.split("/") if part != ""]  # Component list without empty pieces.
    # Reject any parent traversal segment before it can be collapsed away.
    if any(part == ".." for part in parts):  # Traversal check.
        raise ValueError(f"path traversal is not permitted: {path}")  # Reject traversal.
    # Drop harmless current-directory segments before normalisation.
    kept = [part for part in parts if part != "."]  # Current-directory segments add no path meaning.
    # Join, normalise separators, and lowercase for the documented allowlist comparison.
    normalised = posixpath.normpath("/".join(kept)).lower() if kept else ""  # Case-insensitive relative comparison.
    # Reject empty or dot-only paths that name no concrete file.
    if not normalised or normalised == ".":  # Require a concrete relative path.
        raise ValueError(f"path does not name a permitted file: {path}")  # Reject non-file paths.
    # Return the normalised relative path for allowlist checks.
    return normalised  # Lowercase slash-normalised relative path.


# Allow only the single section 5 validation-only reference .npz archive.
def assert_npz_allowed(path):  # Raise ValueError for every other path, including test-score names and traversal.
    # Normalise the candidate path before comparing with the frozen allowlist.
    normalised = _normalise_relative_path(path)  # Reject traversal and absolute paths first.
    # Section 5 permits only the one validation-only reference archive.
    if normalised != _ALLOWED_NPZ:  # Exact allowlist check.
        raise ValueError(f"npz path is not permitted: {path}")  # Reject any other .npz path.
    # Return None when the only permitted .npz path is named.
    return None  # Allowed .npz path passes.


# Allow only the six section 7, A6 v2, and A7b run-output paths.
def assert_output_allowed(path):  # Raise ValueError for data, models, artifacts, other files, and traversal.
    # Normalise the candidate path before comparing with the frozen allowlist.
    normalised = _normalise_relative_path(path)  # Reject traversal and absolute paths first.
    # Section 7, A6 v2, and A7b permit only the six declared docs output paths.
    if normalised not in _ALLOWED_OUTPUTS:  # Exact allowlist check.
        raise ValueError(f"output path is not permitted: {path}")  # Reject any other output path.
    # Return None when a permitted run-output path is named.
    return None  # Allowed output path passes.


# Compute the section 6 SHA-256 digest of a caller-supplied file path.
def sha256_file(path):  # Return the lowercase hexadecimal SHA-256 digest.
    # Initialise a SHA-256 hash object for streaming reads.
    digest = hashlib.sha256()  # Standard SHA-256 accumulator.
    # Open the caller-supplied file in binary mode and stream fixed-size chunks.
    with open(path, "rb") as handle:  # Caller is responsible for passing an allowed path.
        # Read chunks until EOF so large frozen artifacts do not need full in-memory loading.
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):  # One-megabyte streaming chunks.
            digest.update(chunk)  # Add each chunk to the digest.
    # Return the standard hexadecimal digest string.
    return digest.hexdigest()  # Lowercase SHA-256 hex digest.


# Compare pre/post hash dictionaries exactly as section 6 requires.
def hash_guard(before, after):  # Return PASS, FAIL, or INCONCLUSIVE.
    # An empty before or after mapping cannot establish hash preservation.
    if not before or not after:  # Empty-mapping check.
        return "INCONCLUSIVE"  # No hashes means no preservation evidence.
    # Any changed hash among common keys violates frozen-artifact preservation even if keys also differ.
    for key in before:  # Walk every key in the pre-run mapping.
        # Only common keys can establish a changed hash before completeness is checked.
        if key in after and before[key] != after[key]:  # Common-key hash inequality check.
            return "FAIL"  # Report the first changed common artifact as FAIL.
    # A key missing on either side cannot establish full preservation when no common hash changed.
    if set(before.keys()) != set(after.keys()):  # Missing or extra key check.
        return "INCONCLUSIVE"  # Incomplete key coverage is inconclusive.
    # Every key matched and every hash was unchanged.
    return "PASS"  # All recorded hashes are preserved.
