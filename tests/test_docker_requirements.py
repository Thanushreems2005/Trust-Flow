# Purpose: Define the A18d contract for lean API Docker requirements and Dockerfile installation.
# Inputs: Repository requirements.txt, requirements-api.txt, and Dockerfile read as text only.
# Outputs: Unittest pass/fail results that must fail RED before the lean requirements file and Dockerfile change exist.
# How to run: .venv\Scripts\python.exe -m unittest tests.test_docker_requirements -v
# Used by: the A18d lean API requirements implementation and the full repository test suite.

# Use unittest for the repository test style.
import unittest

# Resolve repository paths relative to the test file without external dependencies.
from pathlib import Path

# Resolve the repository root as one level above tests/.
REPO_ROOT = Path(__file__).resolve().parents[1]

# Resolve the full shared requirements file used as the source of unchanged pins.
REQUIREMENTS_PATH = REPO_ROOT / "requirements.txt"

# Resolve the lean API requirements file that must exclude torch.
REQUIREMENTS_API_PATH = REPO_ROOT / "requirements-api.txt"

# Resolve the Dockerfile whose install command must use the lean API requirements file.
DOCKERFILE_PATH = REPO_ROOT / "Dockerfile"

# List the dependency names whose pins must be copied unchanged into requirements-api.txt.
REQUIRED_PINS = (
    "fastapi",
    "uvicorn",
    "xgboost",
    "scikit-learn",
    "numpy",
    "pandas",
    "scipy",
)


# Read non-comment requirement lines into a name-to-line mapping.
def _requirement_lines(path):
    # Store requirement name to full stripped pin line.
    pins = {}
    # Walk every line in the file.
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        # Strip surrounding whitespace for comparison.
        line = raw_line.strip()
        # Skip blank lines and comment-only lines.
        if not line or line.startswith("#"):
            # Continue to the next non-pin line.
            continue
        # Split the distribution name before any version specifier.
        name = line.split("==", 1)[0].strip().lower()
        # Record the exact pin line for this dependency.
        pins[name] = line
    # Return the dependency pin mapping.
    return pins


# Cover the lean API requirements file and Dockerfile installation wiring.
class DockerRequirementsTests(unittest.TestCase):
    # Require requirements-api.txt to exist with unchanged pins and no torch line.
    def test_api_requirements_exist_without_torch_and_keep_pins(self):
        # Require the lean requirements file to exist before reading it.
        self.assertTrue(REQUIREMENTS_API_PATH.exists())
        # Read exact pins from the full requirements file as the source of truth.
        full_pins = _requirement_lines(REQUIREMENTS_PATH)
        # Read exact pins from the lean API requirements file.
        api_pins = _requirement_lines(REQUIREMENTS_API_PATH)
        # Require every listed dependency pin to match requirements.txt exactly.
        for package_name in REQUIRED_PINS:
            # Use subTest so a missing or changed pin names the package.
            with self.subTest(package=package_name):
                # Require the full requirements file to contain this pin.
                self.assertIn(package_name, full_pins)
                # Require the lean file to contain the same pin.
                self.assertIn(package_name, api_pins)
                # Require the pin line to be copied unchanged.
                self.assertEqual(api_pins[package_name], full_pins[package_name])
        # Require no torch requirement line in the lean API requirements file.
        self.assertNotIn("torch", api_pins)
        # Also refuse any torch reference line in the lean file text.
        for raw_line in REQUIREMENTS_API_PATH.read_text(encoding="utf-8").splitlines():
            # Check non-comment lines for torch mentions.
            line = raw_line.strip()
            # Ignore blank and comment lines.
            if not line or line.startswith("#"):
                # Continue without checking comment text.
                continue
            # Require no requirement line to mention torch.
            self.assertNotIn("torch", line.lower())

    # Require the Dockerfile to copy and install requirements-api.txt rather than requirements.txt.
    def test_dockerfile_installs_api_requirements(self):
        # Read the Dockerfile as UTF-8 text.
        dockerfile = DOCKERFILE_PATH.read_text(encoding="utf-8")
        # Require the Dockerfile to copy the lean API requirements file.
        self.assertIn("COPY requirements-api.txt", dockerfile)
        # Require the pip install command to use the lean API requirements file.
        self.assertIn("-r requirements-api.txt", dockerfile)
        # Refuse the Dockerfile installing the full torch-bearing requirements file.
        self.assertNotIn("-r requirements.txt", dockerfile)
        # Refuse the Dockerfile copying the full torch-bearing requirements file.
        self.assertNotIn("COPY requirements.txt", dockerfile)


# Run the unittest module directly when invoked as a script.
if __name__ == "__main__":
    # Use unittest's default runner.
    unittest.main()
