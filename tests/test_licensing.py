"""Ensure licensing scope and distribution metadata remain consistent."""
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class Licensing(unittest.TestCase):
    def test_canonical_apache_license(self):
        text = (ROOT / "LICENSE").read_text()
        self.assertIn("Version 2.0, January 2004", text)
        self.assertIn("3. Grant of Patent License.", text)
        self.assertIn("END OF TERMS AND CONDITIONS", text)

    def test_scope_and_upstream_notices_retained(self):
        text = (ROOT / "NOTICE").read_text()
        self.assertIn("CHORUS contributors", text)
        self.assertIn("Model weights, datasets and commercial EDA", text)
        self.assertIn("Copyright 2025 Zhipu AI",
                      (ROOT / "licenses/Slime-Apache-2.0.txt").read_text())
        self.assertIn("MIT", (ROOT / "THIRD_PARTY_NOTICES.md").read_text())

    def test_packaging_and_image_include_notices(self):
        project = (ROOT / "pyproject.toml").read_text()
        self.assertIn('license = {file = "LICENSE"}', project)
        self.assertIn('license-files = ["LICENSE", "NOTICE", "THIRD_PARTY_NOTICES.md", "licenses/*.txt"]', project)
        self.assertIn("LICENSE NOTICE THIRD_PARTY_NOTICES.md",
                      (ROOT / "docker/Dockerfile").read_text())
