"""Static ownership/cache contract checks; Compose integration is tested separately."""
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class DeploymentOwnership(unittest.TestCase):
    def test_services_use_site_output_owner(self):
        compose = (ROOT / "docker/compose.yaml").read_text()
        self.assertIn("RUN_UID:?Set the host output owner UID", compose)
        self.assertIn("RUN_GID:?Set the host output owner GID", compose)
        self.assertIn("cap_drop: [ALL]", compose)
        self.assertNotIn("DAC_OVERRIDE", compose)

    def test_cache_bind_is_precreated_and_separate(self):
        compose = (ROOT / "docker/compose.yaml").read_text()
        self.assertIn("target: /root/slime/third_party/llm4cov_oss/data/cache", compose)
        self.assertIn("create_host_path: false", compose)
        self.assertIn("RUN_DIR/llm4cov_cache", (ROOT / "docs/deployment.md").read_text())

    def test_numeric_uid_can_access_runtime_and_name_caches(self):
        dockerfile = (ROOT / "docker/Dockerfile").read_text()
        self.assertIn("RUN chmod 755 /root", dockerfile)
        self.assertIn("ENV HOME=/tmp/chorus-home USER=chorus LOGNAME=chorus", dockerfile)
