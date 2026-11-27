"""Unit tests for answer_grounding module (v2.0 leave-one-out)."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

from rageval_rag.answer_grounding import (
    grounding_batch,
    grounding_for_qa,
    is_all_docs_required,
    judge_one_doc,
)
from rageval_rag.schema import AnswerGrounding


def _make_qa(rationale_list, question="?", answer="!"):
    from rageval_rag.schema import (
        QAItem, Rationale, ReasoningComplexity, RetrievalDifficulty,
        SourceStructure, Explainability, GenerationInfo,
    )
    return QAItem(
        qa_id="test", question=question, answer=answer,
        rationale=[Rationale(**r) for r in rationale_list],
        reasoning_complexity=ReasoningComplexity(),
        retrieval_difficulty=RetrievalDifficulty(),
        source_structure=SourceStructure(),
        explainability=Explainability(evidence_strictness="hier-ref"),
        retrieval_level="Hard", answer_level="Hard", difficulty_rationale="x",
        generation=GenerationInfo(model="t", prompt_version="v", generated_at="2026-06-27T00:00:00"),
    )


# Mock judge LLM that returns different verdicts based on which doc is hidden
class _MockJudge:
    def __init__(self, verdicts: dict[str, bool]):
        """verdicts: doc_id (= hidden) -> sufficient (True = remaining alone is enough)."""
        self.verdicts = verdicts
        self.calls: list[dict] = []

    def __call__(self, *, prompt: str, **kwargs):
        self.calls.append({"prompt": prompt, **kwargs})
        # Pick hidden doc_id from prompt
        for doc_id, suff in self.verdicts.items():
            if doc_id in prompt:
                return json.dumps({"sufficient": suff, "reason": "test"})
        return json.dumps({"sufficient": False, "reason": "default"})


def test_judge_one_doc_calls_llm_with_correct_substitutions():
    qa = _make_qa([
        {"doc_id": "d1", "text": "本文 A"},
        {"doc_id": "d2", "text": "本文 B"},
    ], question="Q?", answer="A.")
    judge = _MockJudge({"d1": True})
    sufficient, raw = judge_one_doc(
        qa, "d1",
        judge_section="Q={question} A={answer} hid={hidden_doc_id} hid_text={hidden_text} rem={remaining_text}",
        judge_model="m",
        llm=judge,
    )
    assert sufficient is True
    assert len(judge.calls) == 1
    p = judge.calls[0]["prompt"]
    assert "Q=Q?" in p
    assert "A=A." in p
    assert "hid=d1" in p
    assert "本文 A" in p  # hidden
    assert "本文 B" in p  # remaining


def test_judge_one_doc_no_remaining_returns_false():
    """rationale が 1 doc しかない場合、それを伏せたら何も残らないので false。"""
    qa = _make_qa([{"doc_id": "only", "text": "本文"}])
    judge = _MockJudge({"only": True})
    sufficient, _ = judge_one_doc(
        qa, "only",
        judge_section="dummy",
        judge_model="m",
        llm=judge,
    )
    assert sufficient is False
    assert len(judge.calls) == 0  # 呼ばずに早期 return


def test_grounding_for_qa_returns_per_doc_dict():
    qa = _make_qa([
        {"doc_id": "d1", "text": "A"},
        {"doc_id": "d2", "text": "B"},
        {"doc_id": "d1", "text": "A2"},  # 同じ doc_id 2 件
    ])
    judge = _MockJudge({"d1": True, "d2": False})
    ag = grounding_for_qa(qa, judge_section="hid={hidden_doc_id}", judge_model="m", llm=judge)
    assert ag.per_doc_sufficient == {"d1": True, "d2": False}
    assert len(judge.calls) == 2  # unique doc_id 数だけ呼ばれる


def test_is_all_docs_required_only_when_no_doc_is_sufficient():
    assert is_all_docs_required(AnswerGrounding(
        per_doc_sufficient={"d1": False, "d2": False},
        judge_model="m",
        verified_at=datetime.now(),
    )) is True
    assert is_all_docs_required(AnswerGrounding(
        per_doc_sufficient={"d1": True, "d2": False},  # d1 を伏せても OK = d1 不要
        judge_model="m",
        verified_at=datetime.now(),
    )) is False


# ---------- チャンク単位 leave-one-out (2026-07-01 本丸のチャンク単位化) ----------

def test_grounding_uses_chunk_id_as_unit_when_present():
    """同一 doc_id でも chunk_id が異なれば 2 単位として leave-one-out する。"""
    from rageval_rag.schema import Rationale
    qa = _make_qa([
        {"doc_id": "モデル就業規則", "chunk_id": "モデル就業規則__c0037", "text": "本文 A"},
        {"doc_id": "モデル就業規則", "chunk_id": "モデル就業規則__c0190", "text": "本文 B"},
    ])
    judge = _MockJudge({"c0037": True, "c0190": False})
    ag = grounding_for_qa(qa, judge_section="hid={hidden_doc_id}", judge_model="m", llm=judge)
    assert ag.per_doc_sufficient == {
        "モデル就業規則__c0037": True,
        "モデル就業規則__c0190": False,
    }
    assert len(judge.calls) == 2


def test_grounding_falls_back_to_doc_id_without_chunk_id():
    """chunk_id が無い旧データは従来どおり doc_id 単位。"""
    qa = _make_qa([
        {"doc_id": "d1", "text": "本文 A"},
        {"doc_id": "d2", "text": "本文 B"},
    ])
    judge = _MockJudge({"d1": False, "d2": False})
    ag = grounding_for_qa(qa, judge_section="hid={hidden_doc_id}", judge_model="m", llm=judge)
    assert set(ag.per_doc_sufficient.keys()) == {"d1", "d2"}


def test_evidence_unit_on_rationale():
    from rageval_rag.schema import Rationale
    assert Rationale(doc_id="d", chunk_id="d__c0001", text="x").evidence_unit() == "d__c0001"
    assert Rationale(doc_id="d", text="x").evidence_unit() == "d"


def test_grounding_batch_writes_grounded_jsonl(tmp_path):
    qa1 = _make_qa([
        {"doc_id": "d1", "text": "本文 A"},
        {"doc_id": "d2", "text": "本文 B"},
    ], question="Q1", answer="A1")
    qa1.qa_id = "q1"

    in_path = tmp_path / "in.jsonl"
    in_path.write_text(qa1.model_dump_json() + "\n", encoding="utf-8")

    prompt_path = tmp_path / "prompt.md"
    prompt_path.write_text(
        "## [GROUND_CHECK]\n"
        "Q={question} A={answer} hid={hidden_doc_id}\n",
        encoding="utf-8",
    )

    judge = _MockJudge({"d1": False, "d2": True})
    out_path = grounding_batch(
        in_path,
        judge_model="m",
        prompt_path=prompt_path,
        llm=judge,
    )
    lines = out_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    data = json.loads(lines[0])
    assert data["answer_grounding"]["per_doc_sufficient"] == {"d1": False, "d2": True}


# ---------------- v3: 降格処理 ----------------

def _qa_for_demote(qt="multi_hop", per_doc=None):
    from datetime import datetime
    from rageval_rag.schema import (
        AnswerGrounding, Explainability, GenerationInfo, QAItem, Rationale,
        ReasoningComplexity, RetrievalDifficulty, SourceStructure,
    )
    qa = QAItem(
        qa_id="qa_d", question="q?", answer="a",
        rationale=[Rationale(doc_id="d1", page=None, text="t1"),
                   Rationale(doc_id="d2", page=None, text="t2")],
        category=[], aspect=[], kg_query_type=qt, kg_novelty="unknown_relation",
        reasoning_complexity=ReasoningComplexity(), retrieval_difficulty=RetrievalDifficulty(),
        source_structure=SourceStructure(),
        explainability=Explainability(evidence_strictness="hier-ref"),
        retrieval_level="Hard", answer_level="Medium", difficulty_rationale="元の根拠",
        generation=GenerationInfo(model="m", prompt_version="v", generated_at=datetime.now()),
    )
    if per_doc is not None:
        qa.answer_grounding = AnswerGrounding(
            per_doc_sufficient=per_doc, judge_model="j", judge_raw="", verified_at=datetime.now())
    return qa


def test_demote_when_not_all_required():
    from rageval_rag.answer_grounding import demote_if_not_required
    qa = _qa_for_demote(per_doc={"d1": True, "d2": False})  # d1 は伏せても答えが決まる
    assert demote_if_not_required(qa) is True
    assert qa.kg_query_type == "single_fact"
    assert "降格" in qa.difficulty_rationale and "multi_hop" in qa.difficulty_rationale


def test_no_demote_when_all_required():
    from rageval_rag.answer_grounding import demote_if_not_required
    qa = _qa_for_demote(per_doc={"d1": False, "d2": False})
    assert demote_if_not_required(qa) is False
    assert qa.kg_query_type == "multi_hop"


def test_no_demote_for_single_fact_or_missing():
    from rageval_rag.answer_grounding import demote_if_not_required
    qa = _qa_for_demote(qt="single_fact", per_doc={"d1": True, "d2": True})
    assert demote_if_not_required(qa) is False
    qa2 = _qa_for_demote(per_doc=None)
    assert demote_if_not_required(qa2) is False


def test_demote_single_unit_multi_hop():
    from rageval_rag.answer_grounding import demote_single_unit
    from rageval_rag.schema import Rationale
    qa = _qa_for_demote(per_doc=None)
    qa.rationale = [Rationale(doc_id="d1", page=None, text="t1")]  # 1単位
    assert demote_single_unit(qa) is True
    assert qa.kg_query_type == "single_fact"
    assert "矛盾" in qa.difficulty_rationale


def test_demote_single_unit_skips_two_units_and_single_fact():
    from rageval_rag.answer_grounding import demote_single_unit
    qa = _qa_for_demote(per_doc=None)  # d1/d2 の2単位
    assert demote_single_unit(qa) is False
    qa2 = _qa_for_demote(qt="single_fact", per_doc=None)
    qa2.rationale = qa2.rationale[:1]
    assert demote_single_unit(qa2) is False


# ---------------- v3: 判定失敗の分離と降格粒度 ----------------

def test_judge_failure_is_not_counted_as_required():
    """judge が落ちた単位は errors に入り、本丸 (全根拠必須) と認めない。"""
    from rageval_rag.answer_grounding import grounding_for_qa, is_all_docs_required
    from rageval_rag.llm import LLMError
    qa = _qa_for_demote(per_doc=None)

    def judge_down(**kwargs):
        raise LLMError("judge down")

    ag = grounding_for_qa(qa, judge_section="{question}{answer}{hidden_doc_id}"
                          "{hidden_text}{remaining_text}",
                          judge_model="mock", llm=judge_down)
    assert ag.errors == ["d1", "d2"]
    assert ag.per_doc_sufficient == {}
    assert is_all_docs_required(ag) is False


def test_no_demote_when_two_units_still_required():
    """3根拠中1つが冗長でも、残り2つが必須ならマルチホップのまま。"""
    from rageval_rag.answer_grounding import demote_if_not_required
    qa = _qa_for_demote(per_doc={"d1": True, "d2": False, "d3": False})
    assert demote_if_not_required(qa) is False
    assert qa.kg_query_type == "multi_hop"


def test_demote_when_only_one_unit_required():
    from rageval_rag.answer_grounding import demote_if_not_required
    qa = _qa_for_demote(per_doc={"d1": True, "d2": False})
    assert demote_if_not_required(qa) is True
    assert qa.kg_query_type == "single_fact"


def test_no_demote_when_grounding_had_errors():
    from rageval_rag.answer_grounding import demote_if_not_required
    qa = _qa_for_demote(per_doc={"d1": True, "d2": False})
    qa.answer_grounding.errors = ["d3"]
    assert demote_if_not_required(qa) is False


def test_sync_retrieval_difficulty_recomputes_flags():
    from rageval_rag.answer_grounding import sync_retrieval_difficulty
    from rageval_rag.schema import Rationale
    qa = _qa_for_demote(per_doc=None)
    qa.retrieval_difficulty.multi_doc = True
    qa.retrieval_difficulty.multi_chunk = True
    qa.rationale = [Rationale(doc_id="d1", page=None, text="t")]  # 実態は単一
    assert sync_retrieval_difficulty(qa) is True
    assert qa.retrieval_difficulty.multi_doc is False
    assert qa.retrieval_difficulty.multi_chunk is False


def test_demote_single_unit_skips_kg_path_items():
    """回帰: 除外条項1チャンクが正規の形である negation (kg_path 付き) を
    「根拠単位が1つ」規則で降格しないこと (2026-08-04 の誤変換事故)。"""
    from datetime import datetime
    from rageval_rag.answer_grounding import demote_single_unit
    from rageval_rag.schema import KGPathProvenance, QAItem, Rationale
    qa = QAItem(
        qa_id="n", question="Q?", answer="適用されません。",
        rationale=[Rationale(doc_id="a", chunk_id="a__c0001", page=None, text="適用しない")],
        reasoning_complexity={}, retrieval_difficulty={}, source_structure={},
        explainability={"evidence_strictness": "multi-ref"},
        retrieval_level="Hard", answer_level="Medium", difficulty_rationale="",
        kg_query_type="negation_exhaustive",
        kg_path=KGPathProvenance(snapshot_id="s", path_text="p", edges=[],
                                 verifier_model="j", verified_at=datetime.now(),
                                 shape="exclusion"),
        generation={"model": "m", "prompt_version": "v",
                    "generated_at": datetime.now().isoformat()},
    )
    assert demote_single_unit(qa) is False
    assert qa.kg_query_type == "negation_exhaustive"


# ---------------- LOO 降格の可否を型別表から引く (2026-08-08, 監査 rank 24) ----------------

def _kg_path_qa(qt="multi_hop", per_doc=None):
    """kg_path 付き (= KG 経路由来) の QA。LOO では型を動かしてはいけない側。"""
    from datetime import datetime
    from rageval_rag.schema import KGPathProvenance
    qa = _qa_for_demote(qt=qt, per_doc=per_doc)
    qa.kg_path = KGPathProvenance(
        snapshot_id="s", path_text="p", edges=[], verifier_model="j",
        verified_at=datetime.now(), shape="chain",
    )
    return qa


def test_loo_demotable_table_covers_every_kg_query_type():
    """型を足して LOO 列を書き忘れたら落ちる (手書きの第4の型リストへの逆戻り防止)。"""
    from rageval_rag.answer_grounding import LOO_DEMOTABLE_BY_TYPE
    from rageval_rag.tracks.kg_poc import ALL_KG_QUERY_TYPES
    missing = [t for t in ALL_KG_QUERY_TYPES if t not in LOO_DEMOTABLE_BY_TYPE]
    assert missing == [], f"LOO_DEMOTABLE_BY_TYPE に無い型: {missing}"
    assert LOO_DEMOTABLE_BY_TYPE["single_fact"] is False   # 降格先そのもの


def test_loo_demotion_policy_reads_the_table_not_a_hand_written_list():
    from rageval_rag.answer_grounding import LOO_DEMOTABLE_BY_TYPE, loo_demotion_policy
    for qt, demotable in LOO_DEMOTABLE_BY_TYPE.items():
        assert loo_demotion_policy(_qa_for_demote(qt=qt)).allowed is demotable, qt


def test_loo_table_keeps_audited_values_and_synth_only_types_are_not_demoted():
    """降格できる型の表は 98a69b4 の監査時点の値を保つ。合成専用の2型は降格しない。

    kg_path 付きの問いは型にかかわらず loo_demotion_policy が止めるので、この表が
    効くのは kg_path の無い問い (generate 由来・手書き) だけ。設計書4章の LOO 列は
    kg_path 付きの問いについての記述。
    """
    from rageval_rag.answer_grounding import LOO_DEMOTABLE_BY_TYPE, loo_demotion_policy
    assert {t for t, ok in LOO_DEMOTABLE_BY_TYPE.items() if ok} == {
        "multi_hop", "aggregation", "traceability", "negation_exhaustive"}
    assert loo_demotion_policy(_qa_for_demote(qt="aggregation")).allowed is True
    for qt in ("set_difference", "versioning", "single_fact"):
        assert loo_demotion_policy(_qa_for_demote(qt=qt)).allowed is False, qt


def test_unregistered_query_type_is_not_demoted_and_reason_is_recorded():
    """回帰: 表に無い型は黙って降格対象から漏れるのでなく、理由を記録して見送る。"""
    from rageval_rag.answer_grounding import demote_if_not_required
    qa = _qa_for_demote(per_doc={"d1": True, "d2": False})
    qa.kg_query_type = "temporal"          # 将来足した型を模擬 (表には無い)
    assert demote_if_not_required(qa) is False
    assert qa.kg_query_type == "temporal"
    assert "降格見送り" in qa.difficulty_rationale
    assert "表に無い型" in qa.difficulty_rationale


def test_kg_path_guard_records_why_demotion_was_skipped():
    """kg_path 由来を降格しない判断 (既存の意図) を保ちつつ、理由を残すこと。"""
    from rageval_rag.answer_grounding import demote_if_not_required
    qa = _kg_path_qa(per_doc={"d1": True, "d2": False})
    assert demote_if_not_required(qa) is False
    assert qa.kg_query_type == "multi_hop"
    assert "認定ゲート" in qa.difficulty_rationale


def test_demotion_skip_note_is_not_appended_twice():
    """再実行で同じ理由が積み上がらないこと (履歴欄が理由文で埋まる事故の防止)。"""
    from rageval_rag.answer_grounding import demote_if_not_required
    qa = _kg_path_qa(per_doc={"d1": True, "d2": False})
    demote_if_not_required(qa)
    once = qa.difficulty_rationale
    demote_if_not_required(qa)
    assert qa.difficulty_rationale == once


def test_single_fact_skip_is_not_recorded():
    """仕様どおり降格しない型 (single_fact) では履歴を汚さない。"""
    from rageval_rag.answer_grounding import demote_if_not_required
    qa = _qa_for_demote(qt="single_fact", per_doc={"d1": True, "d2": False})
    assert demote_if_not_required(qa) is False
    assert "降格見送り" not in qa.difficulty_rationale
