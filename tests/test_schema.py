"""Tests for the R1 Pydantic schema."""

from datetime import datetime

import pytest
from pydantic import ValidationError

from rageval_rag.aspects import ALL_ASPECTS, ASPECT_TO_CATEGORY
from rageval_rag.schema import (
    Chunk,
    Explainability,
    FilterScores,
    GenerationInfo,
    QAItem,
    Rationale,
    ReasoningComplexity,
    RetrievalDifficulty,
    SourceStructure,
)


def _make_qa(**overrides) -> QAItem:
    base = dict(
        qa_id="qa_0001",
        question="ネジの締付トルクは？",
        answer="12 N·m",
        rationale=[Rationale(doc_id="doc1", page=3, text="締付トルクは12N·mとする")],
        category=["Reasoning"],
        aspect=["quantitative_calc"],
        reasoning_complexity=ReasoningComplexity(quantitative=True),
        retrieval_difficulty=RetrievalDifficulty(),
        source_structure=SourceStructure(),
        explainability=Explainability(evidence_strictness="hier-ref"),
        retrieval_level="Easy",
        answer_level="Medium",
        difficulty_rationale="必要チャンク=1, 推論ステップ=1",
        business_scenario="設計変更影響評価",
        generation=GenerationInfo(model="gpt-oss-20B", prompt_version="v1.0", generated_at=datetime.now()),
    )
    base.update(overrides)
    return QAItem(**base)


def test_qaitem_round_trip():
    qa = _make_qa()
    dumped = qa.model_dump_json()
    loaded = QAItem.model_validate_json(dumped)
    assert loaded.qa_id == qa.qa_id
    assert loaded.review_status == "pending"
    assert loaded.filter_scores.answerability is None
    assert loaded.aspect == ["quantitative_calc"]


def test_invalid_difficulty_rejected():
    with pytest.raises(ValidationError):
        _make_qa(retrieval_level="IMPOSSIBLE")  # type: ignore[arg-type]


def test_unknown_aspect_rejected():
    with pytest.raises(ValidationError):
        _make_qa(aspect=["nonexistent_aspect"])


def test_empty_aspect_allowed_for_old_or_handwritten_data():
    """aspect / category は既定で空リスト (旧データ・手書きデータを読むため)。"""
    qa = _make_qa(aspect=[], category=[])
    assert qa.aspect == []
    assert qa.category == []


def test_all_aspects_round_trip():
    """Every aspect listed in ALL_ASPECTS is accepted and maps to a known category."""
    for aspect in ALL_ASPECTS:
        qa = _make_qa(aspect=[aspect], category=[ASPECT_TO_CATEGORY[aspect]])
        assert aspect in qa.aspect


def test_filter_scores_defaults():
    fs = FilterScores()
    assert fs.answerability is None
    assert fs.leakage is None


def test_chunk_model():
    c = Chunk(chunk_id="c001", doc_id="doc1", page=1, text="hello")
    assert c.text == "hello"


# ---------- 一般向けの問いの往復 (保存・読み込み) ----------

RAG_FIELDS = {
    "qa_id", "question", "answer", "rationale", "category", "aspect",
    "reasoning_complexity", "retrieval_difficulty", "source_structure", "explainability",
    "retrieval_level", "answer_level", "difficulty_rationale", "business_scenario",
    "rag_verification", "answer_grounding",
    "generation", "filter_scores", "review_status", "reviewed_by", "reviewed_at",
}


def test_qaitem_fields_are_the_rag_fields():
    """問いの項目は 5カテゴリ・25観点、診断の4軸、難易度、検証結果と運用メタだけ。"""
    assert set(QAItem.model_fields) == RAG_FIELDS


def _full_general_qa() -> QAItem:
    """作問から検品・点検・実測までの欄をすべて埋めた一般向けの問い (手組み)。"""
    from rageval_rag.schema import AnswerGrounding, RAGVerification
    qa = _make_qa(
        qa_id="auto_0123abcd",
        question="点検記録の保存年限と、記録を残す様式はどう定められていますか",
        answer="保存年限は5年で、様式第6号を用いる。",
        rationale=[
            Rationale(doc_id="規程A", chunk_id="規程A__c0003", page=2,
                      text="点検の記録は5年間保存しなければならない。"),
            Rationale(doc_id="様式集B", chunk_id="様式集B__c0010", page=7,
                      text="点検記録は様式第6号による。"),
        ],
        category=["Integration"],
        aspect=["multi_doc_reference"],
        reasoning_complexity=ReasoningComplexity(multi_step=True, output_type="list"),
        retrieval_difficulty=RetrievalDifficulty(multi_doc=True, multi_chunk=True),
        source_structure=SourceStructure(tables_charts=True),
        explainability=Explainability(evidence_strictness="multi-ref"),
        retrieval_level="Hard",
        answer_level="Medium",
        business_scenario=None,
    )
    qa.filter_scores = FilterScores(
        answerability=4.5, leakage="pass", grounding=5.0, uniqueness=0.3,
        difficulty_match="aligned", rationale_grounded=1.0,
    )
    qa.answer_grounding = AnswerGrounding(
        per_doc_sufficient={"規程A__c0003": False, "様式集B__c0010": False},
        judge_model="judge", judge_raw="{}", verified_at=datetime(2026, 11, 27, 10, 0),
    )
    qa.rag_verification = RAGVerification(
        top_k=10, retrieved_chunk_ids=["規程A__c0003"], retrieval_mode="hybrid_rerank",
        retrieval_hit_doc=True, retrieval_hit_chunk=False, retrieval_hit_ratio=0.5,
        retrieval_hit=True, rag_answer="5年", answer_match="partial", judge_raw="partial",
        rag_model="gen", judge_model="judge", verified_at=datetime(2026, 11, 27, 10, 5),
    )
    qa.review_status = "accepted"
    qa.reviewed_by = "reviewer"
    qa.reviewed_at = datetime(2026, 11, 27, 11, 0)
    return qa


def test_full_general_item_round_trips_through_jsonl(tmp_path):
    qa = _full_general_qa()
    path = tmp_path / "batch.jsonl"
    path.write_text(qa.model_dump_json() + "\n", encoding="utf-8")
    loaded = [QAItem.model_validate_json(l)
              for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert loaded == [qa]
    assert loaded[0].rationale[1].evidence_unit() == "様式集B__c0010"
    assert loaded[0].rag_verification.answer_match == "partial"


def test_unknown_fields_in_old_jsonl_are_ignored():
    """旧版が書いた余分な欄があっても読み込める (欄は捨てる)。"""
    import json
    old = _make_qa().model_dump(mode="json")
    old["legacy_field"] = {"anything": 1}
    loaded = QAItem.model_validate_json(json.dumps(old, ensure_ascii=False))
    assert "legacy_field" not in loaded.model_dump()
    assert loaded.qa_id == "qa_0001"
