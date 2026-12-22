"""Upgrading from a bundle that carried mutable data must be non-destructive."""
import tempfile
import unittest
from pathlib import Path

import build


class BuildTest(unittest.TestCase):
    def test_protect_legacy_bundles(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for name in ("TragictoryPhysics/_internal/data", "TragictoryPhysics.app/Contents/Resources/data"):
                db = root / name / "physics_data.sqlite"
                db.parent.mkdir(parents=True)
                db.write_bytes(b"original")
                with self.assertRaisesRegex(RuntimeError, "physics_data.sqlite"):
                    build.check_destination(root)
                self.assertEqual(db.read_bytes(), b"original")
                db.unlink()
                build.check_destination(root)
