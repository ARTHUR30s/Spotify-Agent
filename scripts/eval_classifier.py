from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from dotenv import load_dotenv

from src.classifier import (
    GenreClassifier,
    STANDARD_GENRES,
    infer_tag_hint_genre,
    map_legacy_genre,
    retrieve_few_shot_corrections,
)
from src.db import StateDB
from src.logger import setup_logging

load_dotenv()

DEFAULT_DATASET = Path("data/golden_eval.sample.jsonl")


def load_eval_dataset(path: Path) -> list[dict]:
    records: list[dict] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        records.append(json.loads(line))
    return records


def compute_classification_metrics(
    records: list[dict],
    predictions: dict[str, str],
    labels: tuple[str, ...] = STANDARD_GENRES,
) -> dict:
    """Computes overall accuracy, per-genre precision/recall/F1, macro F1, and confusion matrix."""
    confusion: dict[str, dict[str, int]] = {
        exp: {pred: 0 for pred in labels}
        for exp in labels
    }
    correct = 0
    total = 0

    for rec in records:
        tid = rec["track_id"]
        exp = map_legacy_genre(rec["expected_genre"])
        pred = map_legacy_genre(predictions.get(tid, "Electronic & Chill"))
        if exp in confusion and pred in confusion[exp]:
            confusion[exp][pred] += 1
        if exp == pred:
            correct += 1
        total += 1

    per_genre: dict[str, dict] = {}
    f1_scores: list[float] = []
    for genre in labels:
        tp = confusion[genre][genre]
        fp = sum(confusion[other][genre] for other in labels if other != genre)
        fn = sum(confusion[genre][other] for other in labels if other != genre)
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
        support = tp + fn
        per_genre[genre] = {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "support": support,
        }
        if support > 0:
            f1_scores.append(f1)

    accuracy = (correct / total) if total > 0 else 0.0
    macro_f1 = (sum(f1_scores) / len(f1_scores)) if f1_scores else 0.0
    return {
        "total": total,
        "correct": correct,
        "accuracy": round(accuracy, 4),
        "macro_f1": round(macro_f1, 4),
        "per_genre": per_genre,
        "confusion_matrix": confusion,
    }


def format_eval_report(metrics: dict, title: str = "Classifier Evaluation") -> str:
    lines = [
        f"\n=== {title} ===",
        f"Samples  : {metrics['total']}",
        f"Accuracy : {metrics['accuracy'] * 100:.1f}% ({metrics['correct']}/{metrics['total']})",
        f"Macro F1 : {metrics['macro_f1']:.4f}",
        "\nPer-Genre Metrics:",
        f"  {'Genre':<22} | {'Prec':>6} | {'Rec':>6} | {'F1':>6} | {'Supp':>4}",
        "  " + "-" * 56,
    ]
    for g, m in metrics["per_genre"].items():
        lines.append(
            f"  {g:<22} | {m['precision']:>6.3f} | {m['recall']:>6.3f} | {m['f1']:>6.3f} | {m['support']:>4}"
        )

    lines.append("\nConfusion Matrix (rows=expected, cols=predicted):")
    short = {g: g[:5] for g in STANDARD_GENRES}
    header = "  " + f"{'Exp\\Pred':<20}" + " ".join(f"{short[g]:>6}" for g in STANDARD_GENRES)
    lines.append(header)
    for exp in STANDARD_GENRES:
        row_vals = " ".join(f"{metrics['confusion_matrix'][exp][pred]:>6}" for pred in STANDARD_GENRES)
        lines.append(f"  {exp:<20}{row_vals}")
    return "\n".join(lines)


def compare_reports(old_report: dict, new_report: dict) -> dict:
    acc_delta = round(new_report["accuracy"] - old_report["accuracy"], 4)
    f1_delta = round(new_report["macro_f1"] - old_report["macro_f1"], 4)
    return {
        "old_accuracy": old_report["accuracy"],
        "new_accuracy": new_report["accuracy"],
        "accuracy_delta": acc_delta,
        "old_macro_f1": old_report["macro_f1"],
        "new_macro_f1": new_report["macro_f1"],
        "macro_f1_delta": f1_delta,
        "regressed": f1_delta < -0.01 or acc_delta < -0.01,
    }


def run_eval(
    dataset_path: Path,
    mode: str = "offline_mock",
    db: StateDB | None = None,
    predictions_file: Path | None = None,
) -> dict:
    records = load_eval_dataset(dataset_path)
    predictions: dict[str, str] = {}

    if mode == "offline_mock":
        for rec in records:
            hint, _ = infer_tag_hint_genre(rec.get("tags") or [])
            predictions[rec["track_id"]] = hint or "Electronic & Chill"
    elif mode == "cached_predictions":
        if predictions_file and predictions_file.exists():
            predictions = json.loads(predictions_file.read_text(encoding="utf-8"))
        elif db is not None:
            for rec in records:
                tr = db.get_track(rec["track_id"])
                if tr:
                    predictions[rec["track_id"]] = tr["genre"]
    elif mode == "live_gemini":
        clf = GenreClassifier()
        for rec in records:
            track_input = {
                "id": rec["track_id"],
                "name": rec["title"],
                "artists": rec["artist"],
                "album": rec.get("album", ""),
            }
            # Strictly exclude the evaluated track_id to prevent data leakage
            corrections = (
                retrieve_few_shot_corrections(
                    db,
                    track_input,
                    exclude_track_id=rec["track_id"],
                    k=8,
                    tags=rec.get("tags") or [],
                )
                if db is not None
                else []
            )
            verdict = clf.classify(track_input, corrections=corrections, tags=rec.get("tags") or [])
            predictions[rec["track_id"]] = verdict.primary_genre
    else:
        raise ValueError(f"Unsupported mode: {mode}")

    metrics = compute_classification_metrics(records, predictions)
    return {
        "mode": mode,
        "dataset": str(dataset_path),
        "predictions": predictions,
        **metrics,
    }


def main() -> int:
    setup_logging()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(description="Offline golden evaluation harness for the genre classifier.")
    parser.add_argument("--dataset", default=str(DEFAULT_DATASET), help="Path to golden eval JSONL file.")
    parser.add_argument(
        "--mode",
        choices=("offline_mock", "cached_predictions", "live_gemini"),
        default="offline_mock",
        help="Evaluation mode (default: offline_mock — zero API tokens).",
    )
    parser.add_argument("--predictions", default=None, help="JSON map {track_id: genre} for cached_predictions mode.")
    parser.add_argument("--output", default=None, help="Optional path to save JSON report.")
    parser.add_argument("--compare", nargs=2, metavar=("OLD_JSON", "NEW_JSON"), help="Compare two saved eval JSON reports.")
    parser.add_argument("--db", default=os.getenv("DB_PATH", "agent_state.db"), help="Path to SQLite DB.")
    args = parser.parse_args()

    if args.compare:
        old_r = json.loads(Path(args.compare[0]).read_text(encoding="utf-8"))
        new_r = json.loads(Path(args.compare[1]).read_text(encoding="utf-8"))
        diff = compare_reports(old_r, new_r)
        print(json.dumps(diff, indent=2))
        return 1 if diff["regressed"] else 0

    db = StateDB(args.db)
    try:
        report = run_eval(
            dataset_path=Path(args.dataset),
            mode=args.mode,
            db=db,
            predictions_file=Path(args.predictions) if args.predictions else None,
        )
        print(format_eval_report(report, title=f"Classifier Eval ({args.mode})"))
        if args.output:
            out_path = Path(args.output)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
            print(f"\nSaved evaluation report to {out_path}.")
        return 0
    finally:
        db.close()


if __name__ == "__main__":
    raise SystemExit(main())
