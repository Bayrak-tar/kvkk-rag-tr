"""Deney JSON'larından eşleştirilmiş bootstrap farkı, kategori kırılımı ve hata listesi üretir."""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Any

SAMPLES = 10_000
SEED = 42


def paired_bootstrap(
    baseline: list[float], candidate: list[float], *, samples: int = SAMPLES, seed: int = SEED
) -> tuple[float, float, float]:
    """Soru bazında eşleştirilmiş ortalama farkı ve %95 yüzdelik aralığını döndürür."""
    if not baseline or len(baseline) != len(candidate):
        raise ValueError("Karşılaştırılan deneylerde aynı sayıda ve en az bir soru olmalı.")
    differences = [new - old for old, new in zip(baseline, candidate, strict=True)]
    generator = random.Random(seed)
    count = len(differences)
    means = sorted(sum(generator.choices(differences, k=count)) / count for _ in range(samples))
    return mean(differences), means[int(samples * 0.025)], means[int(samples * 0.975) - 1]


def load_experiments(results_dir: Path) -> dict[str, dict[str, Any]]:
    """Karşılaştırılabilir deneyleri yükler; korpus veya soru seti farklıysa durur."""
    experiments: dict[str, dict[str, Any]] = {}
    for path in sorted(results_dir.glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        if "metadata" in data and data.get("per_question"):
            experiments[data["metadata"]["experiment_id"]] = data
    if not experiments:
        raise ValueError(f"{results_dir} altında deney JSON'u bulunamadı.")
    for field in ("corpus_sha256", "question_set_sha256"):
        if len({data["metadata"].get(field) for data in experiments.values()}) > 1:
            raise ValueError(
                f"Deneylerin {field} değerleri farklı; hepsini aynı korpus ve sorularla "
                "yeniden çalıştırın (python -m eval.pilot)."
            )
    return experiments


def _rows(data: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {row["question_id"]: row for row in data["per_question"]}


def build_report(experiments: dict[str, dict[str, Any]], baseline_id: str, metric: str) -> str:
    """Yalnızca kayıtlı soru bazlı sonuçlardan Markdown raporu oluşturur."""
    if baseline_id not in experiments:
        raise ValueError(f"Baseline deneyi bulunamadı: {baseline_id}")
    rows = {name: _rows(data) for name, data in experiments.items()}
    question_ids = sorted(rows[baseline_id])
    if any(sorted(items) != question_ids for items in rows.values()):
        raise ValueError("Deneylerin soru kimlikleri aynı değil.")

    lines = [
        "# Pilot retrieval analizi",
        "",
        "> `python -m eval.analyze` ile üretilmiştir. Etiketler uzman onaylı değilse "
        "sonuçlar keşifseldir.",
        "",
        f"## {metric}: `{baseline_id}` deneyine göre fark",
        "",
        f"{len(question_ids)} soru, eşleştirilmiş bootstrap ({SAMPLES} örneklem, seed {SEED}). "
        "Aralık 0'ı içeriyorsa fark bu sette kesin değildir.",
        "",
        f"| Deney | {metric} | Fark | %95 aralık | 0'ı içeriyor mu? |",
        "| --- | ---: | ---: | --- | --- |",
    ]
    base = [float(rows[baseline_id][key][metric]) for key in question_ids]
    for name, items in rows.items():
        values = [float(items[key][metric]) for key in question_ids]
        if name == baseline_id:
            lines.append(f"| {name} | {mean(values):.4f} | baseline | — | — |")
            continue
        difference, low, high = paired_bootstrap(base, values)
        verdict = "Evet" if low <= 0 <= high else "Hayır"
        lines.append(
            f"| {name} | {mean(values):.4f} | {difference:+.4f} "
            f"| [{low:+.4f}, {high:+.4f}] | {verdict} |"
        )

    categories: dict[str, list[str]] = defaultdict(list)
    for key in question_ids:
        categories[str(rows[baseline_id][key].get("category") or "belirsiz")].append(key)
    lines += [
        "",
        f"## Kategori bazında {metric}",
        "",
        "Az sorulu kategorilerde tek bir soru ortalamayı belirgin değiştirir.",
        "",
        "| Kategori | Soru | " + " | ".join(rows) + " |",
        "| --- | ---: | " + " | ".join(["---:"] * len(rows)) + " |",
    ]
    for category, keys in sorted(categories.items(), key=lambda item: (-len(item[1]), item[0])):
        averages = [mean(float(items[key][metric]) for key in keys) for items in rows.values()]
        cells = [f"{value:.3f}" for value in averages]
        lines.append(f"| {category} | {len(keys)} | " + " | ".join(cells) + " |")

    missed = [
        key
        for key in question_ids
        if all(float(items[key][metric]) == 0 for items in rows.values())
    ]
    lines += ["", f"## Hiçbir deneyin bulamadığı sorular ({len(missed)})", ""]
    for key in missed:
        row = rows[baseline_id][key]
        gold = ", ".join(f"`{item}`" for item in row["gold_article_ids"])
        lines.append(f"- **{key}** {row['question']} Beklenen: {gold}")
    if not missed:
        lines.append("Yok.")
    return "\n".join(lines) + "\n"


def main() -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=Path("results/preliminary"))
    parser.add_argument("--output", type=Path, default=Path("results/preliminary/analysis.md"))
    parser.add_argument("--baseline", default="pilot-draft-hybrid-e5-article")
    parser.add_argument("--metric", default="recall@5")
    args = parser.parse_args()
    report = build_report(load_experiments(args.results_dir), args.baseline, args.metric)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(report, encoding="utf-8")
    print(args.output)


if __name__ == "__main__":
    main()
