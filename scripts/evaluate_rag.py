"""Evaluate policy RAG retrieval, citations, and abstention quality."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rag.evaluation.evaluator import evaluate_rag


def main() -> None:
    report = evaluate_rag(k=3, save_report=True)
    print(json.dumps({k: v for k, v in report.items() if k != "cases"}, indent=2))
    failures = [c for c in report["cases"] if not c["passed"]]
    if failures:
        print(f"Failed cases ({len(failures)}):")
        for f in failures:
            print(" ", f)


if __name__ == "__main__":
    main()
