"""Pilot retrieval deneylerinin tamamını tek komutla ve aynı korpusta çalıştırır."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

INDEX_CONFIGS = ("configs/rag.json", "configs/rag-bge-m3.json")
EXPERIMENT_CONFIGS = (
    "configs/eval-pilot-bm25.json",
    "configs/eval-pilot-vector.json",
    "configs/eval-pilot-hybrid.json",
    "configs/eval-pilot-hybrid-e5-rerank.json",
    "configs/eval-pilot-vector-bge-m3.json",
    "configs/eval-pilot-hybrid-bge-m3.json",
)
RESULTS_DIR = "results/preliminary"


def build_steps(*, skip_index: bool = False) -> list[list[str]]:
    """Çalıştırılacak modül komutlarını sırayla döndürür."""
    steps: list[list[str]] = []
    if not skip_index:
        steps += [["src.retrieval.index_cli", "--config", path] for path in INDEX_CONFIGS]
    steps += [["eval.run", "--config", path] for path in EXPERIMENT_CONFIGS]
    steps.append(
        ["eval.compare", "--results-dir", RESULTS_DIR, "--output-dir", f"{RESULTS_DIR}/comparison"]
    )
    steps.append(
        ["eval.analyze", "--results-dir", RESULTS_DIR, "--output", f"{RESULTS_DIR}/analysis.md"]
    )
    return steps


def main() -> None:
    """Her adımı ayrı süreçte çalıştırır; böylece model belleği adımlar arasında boşalır."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-index", action="store_true", help="Mevcut indeksleri kullan.")
    parser.add_argument("--dry-run", action="store_true", help="Komutları yalnızca yazdır.")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    steps = build_steps(skip_index=args.skip_index)
    for number, step in enumerate(steps, start=1):
        print(f"[{number}/{len(steps)}] python -m {' '.join(step)}", flush=True)
        if not args.dry_run:
            subprocess.run([sys.executable, "-m", *step], cwd=root, check=True)


if __name__ == "__main__":
    main()
