import unittest
from pathlib import Path

from src.data.synthetic import step01_generate_normal_histories as step01
from src.data.synthetic import step02_generate_ato_scenarios as step02
from src.data.synthetic.config import NORMAL_HISTORY_FILE, SYNTHETIC_DATA_DIR


class SyntheticGeneratorArgsTests(unittest.TestCase):
    def test_step01_default_output_dir_is_unchanged(self):
        args = step01.parse_args([])
        self.assertEqual(args.output_dir, SYNTHETIC_DATA_DIR)

    def test_step01_accepts_custom_output_dir(self):
        args = step01.parse_args(["--output-dir", "custom-output"])
        self.assertEqual(args.output_dir, Path("custom-output"))

    def test_step02_defaults_are_unchanged(self):
        args = step02.parse_args([])
        self.assertEqual(args.normal_input, NORMAL_HISTORY_FILE)
        self.assertEqual(args.output_dir, SYNTHETIC_DATA_DIR)

    def test_step02_accepts_custom_input_and_output_dir(self):
        args = step02.parse_args([
            "--normal-input",
            "custom-normal.csv",
            "--output-dir",
            "custom-output",
        ])
        self.assertEqual(args.normal_input, Path("custom-normal.csv"))
        self.assertEqual(args.output_dir, Path("custom-output"))


if __name__ == "__main__":
    unittest.main()
