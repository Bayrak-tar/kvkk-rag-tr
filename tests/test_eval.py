"""Evaluation dataset, retrieval metrics, citation heuristic and reports tests."""

import json
import re
from pathlib import Path

import pytest

from eval.analyze import build_report, load_experiments, paired_bootstrap
from eval.compare import compare
from eval.dataset import load_questions
from eval.metrics.faithfulness import citation_support_check
from eval.metrics.retrieval import retrieval_metrics
from eval.pilot import EXPERIMENT_CONFIGS, INDEX_CONFIGS, build_steps
from src.retrieval.store import VectorHit


def _hit(chunk_id: str, article_no: str) -> VectorHit:
    return VectorHit(
        chunk_id=chunk_id,
        text=chunk_id,
        metadata={"source_id": "kvkk-6698", "article_no": article_no},
        distance=0.1,
    )


def test_question_loader_defaults_to_validated_only(tmp_path) -> None:
    path = tmp_path / "questions.jsonl"
    records = [
        {
            "id": "Q-1",
            "question": "Soru?",
            "gold_article_ids": ["kvkk-6698:11"],
            "reference_answer": "Yanıt.",
            "source_urls": ["https://example.test/law"],
            "status": "draft",
        },
        {
            "id": "Q-2",
            "question": "Soru 2?",
            "gold_article_ids": ["kvkk-6698:12"],
            "reference_answer": "Yanıt 2.",
            "source_urls": ["https://example.test/law"],
            "status": "validated",
        },
    ]
    path.write_text("\n".join(json.dumps(item) for item in records), encoding="utf-8")

    assert [question.question_id for question in load_questions(path)] == ["Q-2"]
    assert len(load_questions(path, statuses={"draft", "validated"})) == 2


def test_retrieval_metrics_deduplicates_chunks_by_article() -> None:
    metrics = retrieval_metrics(
        [_hit("chunk-a", "10"), _hit("chunk-b", "10"), _hit("chunk-c", "11")],
        ["kvkk-6698:11"],
        k=2,
    )

    assert metrics == {"recall@2": 1.0, "mrr@2": 0.5, "ndcg@2": pytest.approx(0.6309, abs=1e-4)}


def test_citation_support_check_reports_uncited_claims() -> None:
    result = citation_support_check("İlk iddia [S1]. İkinci iddia.", {"S1"})

    assert result["citation_coverage"] == 0.5
    assert result["uncited_sentences"] == ["İkinci iddia."]
    assert result["check_type"] == "citation_coverage_heuristic"


def test_abstention_is_excluded_from_citation_coverage() -> None:
    result = citation_support_check("İlgili bağlamda bulunamadı.", set())

    assert result["citation_coverage"] is None
    assert result["abstained"] is True


def test_comparison_writes_only_from_existing_result_json(tmp_path) -> None:
    results = tmp_path / "results"
    results.mkdir()
    (results / "one.json").write_text(
        json.dumps(
            {
                "metadata": {
                    "experiment_id": "bm25-one",
                    "retrieval_strategy": "bm25",
                    "question_count": 1,
                    "ks": [1],
                },
                "aggregate_metrics": {"recall@1": 0.5, "mrr@1": 0.5, "ndcg@1": 0.5},
            }
        ),
        encoding="utf-8",
    )
    output = tmp_path / "comparison"

    paths = compare(results, output)

    assert all(path.is_file() for path in paths)
    assert "bm25-one" in paths[1].read_text(encoding="utf-8")
    assert "0.500" in paths[2].read_text(encoding="utf-8")


def test_seed_dataset_has_82_draft_questions_and_default_load_is_empty() -> None:
    path = Path("eval/questions/kvkk_seed.jsonl")

    assert len(load_questions(path, statuses={"draft"})) == 82
    assert load_questions(path) == []


def test_question_files_have_no_corrupted_turkish_characters() -> None:
    """Hatalı kodlamayla '?' olmuş harfleri yakalar (ör. 'Ki?isel', 'karar? ve')."""
    corrupted = re.compile(r"\w\?\w|(?:^|\s)\?\w|\?\s+\w|\?\?")
    for path in Path("eval/questions").glob("*.jsonl"):
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            record = json.loads(line)
            assert not corrupted.search(record["question"]), record["id"]
            assert "?" not in str(record.get("category") or ""), record["id"]
            assert "?" not in str(record.get("review_notes") or ""), record["id"]


def _experiment(name: str, scores: list[float], corpus: str = "same") -> dict:
    return {
        "metadata": {
            "experiment_id": name,
            "corpus_sha256": corpus,
            "question_set_sha256": "questions",
        },
        "aggregate_metrics": {"recall@5": sum(scores) / len(scores)},
        "per_question": [
            {
                "question_id": f"Q-{index}",
                "question": "Soru?",
                "category": "genel",
                "gold_article_ids": ["law:1"],
                "recall@5": score,
            }
            for index, score in enumerate(scores)
        ],
    }


def test_paired_bootstrap_is_deterministic_and_checks_length() -> None:
    assert paired_bootstrap([0.0] * 5, [1.0] * 5, samples=100) == (1.0, 1.0, 1.0)
    first = paired_bootstrap([0.0, 1.0, 0.0], [1.0, 1.0, 0.0], samples=200)
    assert first == paired_bootstrap([0.0, 1.0, 0.0], [1.0, 1.0, 0.0], samples=200)
    with pytest.raises(ValueError):
        paired_bootstrap([0.0], [1.0, 0.0])


def test_analysis_reports_difference_and_common_misses() -> None:
    experiments = {
        "base": _experiment("base", [0.0, 0.0, 1.0]),
        "new": _experiment("new", [0.0, 1.0, 1.0]),
    }

    report = build_report(experiments, "base", "recall@5")

    assert "+0.3333" in report
    assert "bulamadığı sorular (1)" in report
    assert "**Q-0**" in report


def test_analysis_rejects_results_from_different_corpora(tmp_path) -> None:
    for name in ("one", "two"):
        data = _experiment(name, [1.0], corpus=name)
        (tmp_path / f"{name}.json").write_text(json.dumps(data), encoding="utf-8")

    with pytest.raises(ValueError, match="corpus_sha256"):
        load_experiments(tmp_path)


def test_pilot_configs_exist_and_have_unique_ids() -> None:
    configs = [json.loads(Path(path).read_text(encoding="utf-8")) for path in EXPERIMENT_CONFIGS]

    assert len({config["experiment_id"] for config in configs}) == len(configs)
    assert all(Path(config["rag_config"]).is_file() for config in configs)
    assert len(build_steps()) - len(build_steps(skip_index=True)) == len(INDEX_CONFIGS)
