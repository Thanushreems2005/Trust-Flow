# Purpose: Define the failing-first static contract for A25b hardened Docker image files.
# Inputs: Existing Dockerfile and .dockerignore read as UTF-8 text without modifying any data or model files.
# Outputs: Unittest pass/fail results for non-root user, /ready healthcheck, restricted ownership, and required ignore entries.
# How to run: .venv\Scripts\python.exe -m unittest tests.test_docker_files -v
# Used by: the A25b Dockerfile and .dockerignore hardening implementation plus docs/docker.md.

# Use unittest for the repository test style.
import unittest

# Resolve repository paths relative to this test file without external dependencies.
from pathlib import Path

# Resolve the repository root as one level above tests/.
REPO_ROOT = Path(__file__).resolve().parents[1]

# Resolve the existing Dockerfile that defines the API image.
DOCKERFILE_PATH = REPO_ROOT / "Dockerfile"

# Resolve the existing .dockerignore file that controls the build context.
DOCKERIGNORE_PATH = REPO_ROOT / ".dockerignore"


# Read non-comment Dockerfile instructions as stripped lines for static checks.
def _docker_instructions():
    # Collect instruction lines while ignoring comments and blank lines.
    instructions = []
    # Walk every raw Dockerfile line.
    for raw_line in DOCKERFILE_PATH.read_text(encoding="utf-8").splitlines():
        # Strip surrounding whitespace before checking the line.
        line = raw_line.strip()
        # Skip blank lines and comment lines.
        if not line or line.startswith("#"):
            # Continue to the next real Dockerfile instruction.
            continue
        # Store one real Dockerfile instruction.
        instructions.append(line)
    # Return all real Dockerfile instructions in file order.
    return instructions


# Read non-comment .dockerignore patterns as exact stripped lines.
def _dockerignore_entries():
    # Collect ignore patterns while ignoring comments and blank lines.
    entries = []
    # Walk every raw .dockerignore line.
    for raw_line in DOCKERIGNORE_PATH.read_text(encoding="utf-8").splitlines():
        # Strip surrounding whitespace before checking the line.
        line = raw_line.strip()
        # Skip blank lines and comment lines.
        if not line or line.startswith("#"):
            # Continue to the next real ignore pattern.
            continue
        # Store one ignore pattern exactly as Docker will read it.
        entries.append(line)
    # Return all ignore patterns in file order.
    return entries


# Cover the static hardening requirements for the Docker image files.
class DockerFileHardeningTests(unittest.TestCase):
    # Require a fixed non-root USER directive set to uid 10001.
    def test_dockerfile_has_non_root_user_10001(self):
        # Select every USER instruction from the Dockerfile.
        user_lines = [
            line
            for line in _docker_instructions()
            if line.upper().startswith("USER ")
        ]
        # Require at least one explicit USER instruction.
        self.assertTrue(user_lines, "Dockerfile must define USER")
        # Read the effective final USER value from the last USER instruction.
        user_value = user_lines[-1].split(None, 1)[1].strip()
        # Reject root and numeric uid zero values.
        self.assertNotIn(user_value.lower(), {"root", "0", "0:0"})
        # Require the fixed uid 10001 specified for the hardened image.
        self.assertIn("10001", user_value)

    # Require a /ready healthcheck that uses Python urllib instead of curl.
    def test_dockerfile_has_python_urllib_healthcheck_on_ready(self):
        # Select every HEALTHCHECK instruction from the Dockerfile.
        health_lines = [
            line
            for line in _docker_instructions()
            if line.upper().startswith("HEALTHCHECK ")
        ]
        # Require at least one explicit HEALTHCHECK instruction.
        self.assertTrue(health_lines, "Dockerfile must define HEALTHCHECK")
        # Join healthcheck lines into lowercase text for command checks.
        health_text = " ".join(health_lines).lower()
        # Require the healthcheck to call the open readiness route.
        self.assertIn("/ready", health_text)
        # Require Python urllib because the slim base image has no curl.
        self.assertIn("urllib", health_text)
        # Require a Python command in the healthcheck.
        self.assertIn("python", health_text)

    # Require ownership changes only on /app/artifacts/api and never on models or data.
    def test_dockerfile_chowns_only_artifacts_api(self):
        # Select every instruction mentioning chown.
        chown_lines = [
            line
            for line in _docker_instructions()
            if "chown" in line.lower()
        ]
        # Require at least one chown for the writable SQLite directory.
        self.assertTrue(chown_lines, "Dockerfile must chown artifacts/api")
        # Check every chown instruction independently.
        for line in chown_lines:
            # Require the writable directory to be /app/artifacts/api.
            self.assertIn("/app/artifacts/api", line)
            # Never chown the read-only models mount path.
            self.assertNotIn("models", line)
            # Never chown the read-only data mount path.
            self.assertNotIn("data", line)

    # Require the build context to exclude all specified local and sensitive paths.
    def test_dockerignore_lists_required_exclusions(self):
        # Read the exact non-comment ignore patterns.
        entries = set(_dockerignore_entries())
        # List every exclusion required by the hardened build contract.
        required_entries = (
            ".git",
            ".venv",
            "data",
            "models",
            "artifacts",
            "__pycache__",
            "*.csv",
            ".env",
        )
        # Check each required ignore pattern independently.
        for required in required_entries:
            # Use subTest so a missing entry is named clearly.
            with self.subTest(entry=required):
                # Require the exact ignore pattern in .dockerignore.
                self.assertIn(required, entries)


# Run the static Docker file tests directly when invoked as a script.
if __name__ == "__main__":
    # Start unittest discovery for this module.
    unittest.main()
