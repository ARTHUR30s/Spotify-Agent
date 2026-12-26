import tempfile
import unittest
from pathlib import Path

from scripts.eval_classifier import compare_reports, compute_classification_metrics, run_eval
from src.classifier import (
    GenreVerdict,
    infer_tag_hint_genre,
    retrieve_few_shot_corrections,
    should_gate_to_review,
)
from src.db import StateDB


class Phase4ClassifierEvalTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db = StateDB(str(Path(self._tmp.name) / "state.db"))

    def tearDown(self) -> None:
        self.db.close()
        self._tmp.cleanup()

    def test_confidence_gate_and_tag_disagreement(self) -> None:
        low_v = GenreVerdict(
            primary_genre="Pop",
            playlist_name="Auto: Pop",
            mood_summary="Moody",
            confidence=0.50,
            reason="uncertain",
        )
        gated, _, reason = should_gate_to_review(low_v, tags=[], threshold=0.65)
        self.assertTrue(gated)
        self.assertIn("Low confidence", reason)

        high_v = GenreVerdict(
            primary_genre="Pop",
            playlist_name="Auto: Pop",
            mood_summary="Heavy rap beat",
            confidence=0.90,
            reason="pop chorus",
        )
        hint, strength = infer_tag_hint_genre([{"tag": "hip-hop", "weight": 0.9}, {"tag": "rap", "weight": 0.8}])
        self.assertEqual(hint, "Hip-Hop & Rap")
        self.assertGreaterEqual(strength, 0.6)
        gated2, hint2, reason2 = should_gate_to_review(high_v, tags=[("hip-hop", 0.9), ("rap", 0.8)], threshold=0.65)
        self.assertTrue(gated2)
        self.assertEqual(hint2, "Hip-Hop & Rap")
        self.assertIn("disagrees", reason2)

    def test_few_shot_retrieval_excludes_target_track_to_prevent_leakage(self) -> None:
        self.db.upsert_label_correction("t1", "Song One", "Artist A", "Pop", "R&B & Soul", tags_snapshot=["r&b"])
        self.db.upsert_label_correction("t2", "Song Two", "Artist A", "Pop", "R&B & Soul", tags_snapshot=["soul"])
        results = retrieve_few_shot_corrections(
            self.db,
            {"id": "t1", "name": "Song One", "artists": "Artist A"},
            exclude_track_id="t1",
            k=5,
            tags=["r&b"],
        )
        self.assertEqual([r["track_id"] for r in results], ["t2"])

    def test_macro_f1_confusion_matrix_and_offline_eval(self) -> None:
        records = [
            {"track_id": "1", "expected_genre": "Pop"},
            {"track_id": "2", "expected_genre": "Pop"},
            {"track_id": "3", "expected_genre": "Hip-Hop & Rap"},
            {"track_id": "4", "expected_genre": "Rock & Indie"},
        ]
        preds = {"1": "Pop", "2": "Rock & Indie", "3": "Hip-Hop & Rap", "4": "Rock & Indie"}
        m = compute_classification_metrics(records, preds)
        self.assertAlmostEqual(m["accuracy"], 0.75, places=4)
        self.assertEqual(m["confusion_matrix"]["Pop"]["Rock & Indie"], 1)
        self.assertEqual(m["per_genre"]["Hip-Hop & Rap"]["f1"], 1.0)
        # Pop: P=1.0, R=0.5 -> F1=0.6667; Hip-Hop: 1.0; Rock: P=0.5, R=1.0 -> F1=0.6667
        self.assertAlmostEqual(m["macro_f1"], (2 / 3 + 1.0 + 2 / 3) / 3, places=3)

        report = run_eval(Path("data/golden_eval.sample.jsonl"), mode="offline_mock", db=self.db)
        self.assertEqual(report["total"], 12)
        diff = compare_reports({"accuracy": 0.9, "macro_f1": 0.9}, {"accuracy": 0.85, "macro_f1": 0.84})
        self.assertTrue(diff["regressed"])


if __name__ == "__main__":
    unittest.main()
