"""Evaluation harness comparing agent SQL results against reference SQL on Chinook."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

# Allow running directly as `python eval/run_eval.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from agent import answer  # noqa: E402
from db import SQLiteDatabase  # noqa: E402
from schema_index import SchemaIndex  # noqa: E402


def _normalize_cell(val: Any) -> Any:
    """Normalize a cell value so floats and ints compare cleanly."""
    if isinstance(val, float):
        return round(val, 2)
    return val


def normalize_rows(rows: list[tuple[Any, ...]]) -> list[tuple[Any, ...]]:
    """Normalize and sort rows, ignoring column aliases."""
    normed = [tuple(_normalize_cell(v) for v in row) for row in rows]
    return sorted(normed, key=lambda r: tuple((v is None, str(v)) for v in r))


def run_evaluation(
    provider: str | None = None,
    use_retrieval: bool = True,
    limit: int | None = None,
    questions_file: Path | None = None,
) -> dict[str, Any]:
    """Run all evaluation questions and return summary metrics + per-question details."""
    questions_path = questions_file or (PROJECT_ROOT / "eval" / "questions.yaml")
    with questions_path.open("r", encoding="utf-8") as f:
        items = yaml.safe_load(f)["questions"]

    if limit is not None:
        items = items[:limit]

    db = SQLiteDatabase()
    index = SchemaIndex(db=db)
    active_provider = (provider or os.getenv("LLM_PROVIDER", "gemini")).strip().lower()

    results: list[dict[str, Any]] = []
    by_diff: dict[str, list[bool]] = {"easy": [], "medium": [], "hard": []}

    for item in items:
        qid = item["id"]
        difficulty = item["difficulty"]
        question = item["question"]
        ref_sql = item["reference_sql"]

        _, ref_rows = db.run_query(ref_sql, limit=500)
        expected = normalize_rows(ref_rows)

        t0 = time.perf_counter()
        agent_out = answer(
            question=question,
            provider=active_provider,
            use_retrieval=use_retrieval,
            db=db,
            index=index,
        )
        elapsed = time.perf_counter() - t0

        actual = normalize_rows(agent_out["rows"]) if agent_out["success"] else []
        is_correct = agent_out["success"] and (actual == expected)

        by_diff.setdefault(difficulty, []).append(is_correct)
        results.append(
            {
                "id": qid,
                "difficulty": difficulty,
                "question": question,
                "correct": is_correct,
                "attempts": agent_out["attempts"],
                "elapsed_seconds": round(elapsed, 2),
                "agent_sql": agent_out["sql"],
                "reference_sql": ref_sql.strip(),
                "error": None if agent_out["success"] else agent_out["summary"],
            }
        )
        status = "PASS" if is_correct else "FAIL"
        print(f"[{status}] {qid} ({difficulty}) - {agent_out['attempts']} attempt(s), {elapsed:.2f}s")

    total = len(results)
    correct_total = sum(1 for r in results if r["correct"])
    avg_attempts = sum(r["attempts"] for r in results) / total if total else 0.0
    avg_time = sum(r["elapsed_seconds"] for r in results) / total if total else 0.0

    summary = {
        "provider": active_provider,
        "use_retrieval": use_retrieval,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "total_questions": total,
        "correct": correct_total,
        "accuracy_overall": round(100.0 * correct_total / total, 1) if total else 0.0,
        "accuracy_by_difficulty": {
            diff: round(100.0 * sum(vals) / len(vals), 1) if vals else 0.0
            for diff, vals in by_diff.items()
        },
        "avg_attempts": round(avg_attempts, 2),
        "avg_time_seconds": round(avg_time, 2),
        "details": results,
    }

    out_dir = PROJECT_ROOT / "eval" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    date_tag = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_file = out_dir / f"{active_provider}_{date_tag}.json"
    with out_file.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n=== Evaluation Summary ===")
    print(f"Provider       : {active_provider}")
    print(f"Table Retrieval: {use_retrieval}")
    print(f"Overall        : {correct_total}/{total} ({summary['accuracy_overall']}%)")
    for diff, acc in summary["accuracy_by_difficulty"].items():
        print(f"  {diff:<12} : {acc}%")
    print(f"Avg attempts   : {summary['avg_attempts']}")
    print(f"Avg time       : {summary['avg_time_seconds']}s")
    print(f"Saved results  : {out_file}")

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Text-to-SQL evaluation harness.")
    parser.add_argument("--provider", type=str, default=None, help="gemini, groq, or ollama")
    parser.add_argument(
        "--retrieval",
        choices=["on", "off"],
        default="on",
        help="Enable or disable table retrieval",
    )
    parser.add_argument("--limit", type=int, default=None, help="Run only first N questions")
    parser.add_argument(
        "--questions",
        type=Path,
        default=None,
        help="Path to questions YAML file (defaults to eval/questions.yaml)",
    )
    args = parser.parse_args()

    run_evaluation(
        provider=args.provider,
        use_retrieval=(args.retrieval == "on"),
        limit=args.limit,
        questions_file=args.questions,
    )


if __name__ == "__main__":
    main()
