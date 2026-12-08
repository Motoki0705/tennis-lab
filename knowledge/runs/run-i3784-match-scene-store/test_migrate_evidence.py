"""Exercise evidence destination handling before relocation opens any source inputs."""

from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from migrate_scene import run, write_evidence


class MigrationEvidenceTest(unittest.TestCase):
    def test_apply_and_preview_refuse_annotation_and_evaluation_targets(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            match = root / "match_001"
            for name in ("ai_annotation", "human_annotation", "evaluation"):
                protected = match / name / "example.json"
                protected.parent.mkdir(parents=True)
                protected.write_text("original")
                alias = root / f"{name}.json"
                alias.symlink_to(protected)
                for apply in (False, True):
                    for output in (protected, alias, protected.with_name("new.json")):
                        with self.subTest(output=output, apply=apply):
                            args = SimpleNamespace(match=match, evidence=output, apply=apply, **{
                                field: root / field for field in (
                                    "release", "observations", "candidates", "court", "court_drift", "automatic_links",
                                )
                            })
                            with self.assertRaisesRegex(ValueError, "evidence must be outside"):
                                run(args)
                            self.assertEqual(protected.read_text(), "original")

    def test_publish_refuses_to_replace_a_receipt_created_after_validation(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "result.json"
            write_evidence(path, {"first": True})
            original = path.read_bytes()
            with self.assertRaises(FileExistsError):
                write_evidence(path, {"second": True})
            self.assertEqual(path.read_bytes(), original)


if __name__ == "__main__":
    unittest.main()
