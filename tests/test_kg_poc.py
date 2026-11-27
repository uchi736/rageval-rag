"""tracks/kg_poc の派生の軸 (集計区分・認定の状態・関係の種類) の試験.

設計書 kg_poc_design.md の2〜5章 (2026-11-13)。どれも QAItem に列を足さず
集計時に関数で出す軸なので、表の網羅と関数の分岐を値で凍結する。
"""

from __future__ import annotations

from datetime import datetime
from typing import get_args

import pytest

from rageval_rag.schema import (
    Explainability,
    GenerationInfo,
    KGPathEdgeProvenance,
    KGPathProvenance,
    QAItem,
    Rationale,
    ReasoningComplexity,
    RetrievalDifficulty,
    SourceStructure,
)
from rageval_rag.tracks import kg_poc
from rageval_rag.tracks.kg_poc import (
    ALL_KG_EVAL_BUCKETS,
    ALL_KG_QUERY_TYPES,
    ALL_KG_RELATION_CATEGORIES,
    CERTIFICATION_STATE_LABELS,
    CERTIFICATION_STATES,
    FOLLOWS_COMPLIANCE_MARKERS,
    KG_EVAL_BUCKET_LABELS,
    KG_EVAL_SOURCE_BUCKETS,
    KG_QUERY_TYPE_DESCRIPTIONS,
    KG_QUERY_TYPE_LABELS,
    KG_RELATION_CATEGORY_DESCRIPTIONS,
    KG_RELATION_CATEGORY_LABELS,
    PREDICATE_CATEGORY,
    RELATION_CATEGORY_PRIORITY,
    SYNTH_ONLY_QUERY_TYPES,
    certification_state,
    kg_eval_bucket,
    predicate_category,
    primary_relation_category,
    relation_categories,
)


def _edge(predicate: str, obj: str = "O", chunk: str = "d__c0001") -> KGPathEdgeProvenance:
    return KGPathEdgeProvenance(subject="S", predicate=predicate, object=obj,
                                source_chunk_id=chunk, verification_reason="x")


def _qa(*, query_type: str | None = "multi_hop", edges=None, source: str = "kg_covered",
        with_path: bool = True, **overrides) -> QAItem:
    kp = None
    if with_path:
        kp = KGPathProvenance(
            snapshot_id="s", path_text="S -[R]-> O",
            edges=edges if edges is not None else [_edge("REQUIRES")],
            verifier_model="j", verified_at=datetime.now(), source=source,
        )
    base = dict(
        qa_id="q", question="Q?", answer="A",
        rationale=[Rationale(doc_id="d", chunk_id="d__c0001", text="t")],
        reasoning_complexity=ReasoningComplexity(),
        retrieval_difficulty=RetrievalDifficulty(),
        source_structure=SourceStructure(),
        explainability=Explainability(evidence_strictness="hier-ref"),
        retrieval_level="Hard", answer_level="Medium", difficulty_rationale="",
        kg_query_type=query_type, kg_path=kp,
        generation=GenerationInfo(model="m", prompt_version="v", generated_at=datetime.now()),
    )
    base.update(overrides)
    return QAItem(**base)


# ---------------- 型の表 ----------------

def test_query_type_tables_cover_every_type():
    assert set(KG_QUERY_TYPE_LABELS) == set(ALL_KG_QUERY_TYPES)
    assert set(KG_QUERY_TYPE_DESCRIPTIONS) == set(ALL_KG_QUERY_TYPES)
    assert KG_QUERY_TYPE_LABELS["set_difference"] == "集合の差"
    assert KG_QUERY_TYPE_LABELS["versioning"] == "版・改正"


def test_synth_only_types_are_real_types():
    assert SYNTH_ONLY_QUERY_TYPES == ("set_difference", "versioning")
    assert set(SYNTH_ONLY_QUERY_TYPES) <= set(ALL_KG_QUERY_TYPES)


# ---------------- 集計区分 (3章) ----------------

def test_eval_buckets_are_types_plus_sources():
    assert ALL_KG_EVAL_BUCKETS == ALL_KG_QUERY_TYPES + ("kg_missing", "kg_decoy")
    assert KG_EVAL_SOURCE_BUCKETS == ("kg_missing", "kg_decoy")
    assert set(KG_EVAL_BUCKET_LABELS) == set(ALL_KG_EVAL_BUCKETS)
    for qt in ALL_KG_QUERY_TYPES:
        assert KG_EVAL_BUCKET_LABELS[qt] == KG_QUERY_TYPE_LABELS[qt]
    assert KG_EVAL_BUCKET_LABELS["kg_missing"] == "グラフに無い参照"
    assert KG_EVAL_BUCKET_LABELS["kg_decoy"] == "おとり (棄権が正解)"


def test_kg_eval_bucket_prefers_source_over_type():
    """おとりは否定・網羅、kg_missing は multi_hop を名乗るが、区分は系統で数える。"""
    decoy = _qa(query_type="negation_exhaustive", source="kg_decoy")
    missing = _qa(query_type="multi_hop", source="kg_missing")
    covered = _qa(query_type="aggregation")
    assert kg_eval_bucket(decoy) == "kg_decoy"
    assert kg_eval_bucket(missing) == "kg_missing"
    assert kg_eval_bucket(covered) == "aggregation"
    # 札は書き換えない
    assert decoy.kg_query_type == "negation_exhaustive"


def test_kg_eval_bucket_falls_back_to_type_without_kg_path():
    """kg_path の無い手書き・合成も型で数える。型も無ければ None (一般系統)。"""
    assert kg_eval_bucket(_qa(query_type="versioning", with_path=False)) == "versioning"
    assert kg_eval_bucket(_qa(query_type=None, with_path=False)) is None


# ---------------- 認定の状態 (4-2) ----------------

def test_certification_state_tables():
    assert CERTIFICATION_STATES == ("not_applicable", "pending", "certified", "uncertified")
    assert CERTIFICATION_STATE_LABELS == {
        "not_applicable": "対象外", "pending": "未適用",
        "certified": "認定", "uncertified": "不認定",
    }
    assert set(get_args(kg_poc.CertificationState)) == set(CERTIFICATION_STATES)


def test_certification_state_branches():
    assert certification_state(_qa(with_path=False)) == "not_applicable"
    pending = _qa()
    # 既定の certified=True は「未適用」。certified だけを見ると認定に見える
    assert pending.kg_path.certified is True
    assert certification_state(pending) == "pending"
    ok = _qa()
    ok.kg_path.certification_reason = "理由"
    assert certification_state(ok) == "certified"
    ng = _qa()
    ng.kg_path.certified = False
    ng.kg_path.certification_reason = "理由"
    assert certification_state(ng) == "uncertified"


# ---------------- 関係の種類 (5章) ----------------

def test_relation_category_tables():
    assert ALL_KG_RELATION_CATEGORIES == (
        "taxonomy", "composition", "sequence", "causal", "identity", "attribute")
    assert set(KG_RELATION_CATEGORY_LABELS) == set(ALL_KG_RELATION_CATEGORIES)
    assert set(KG_RELATION_CATEGORY_DESCRIPTIONS) == set(ALL_KG_RELATION_CATEGORIES)
    assert KG_RELATION_CATEGORY_LABELS["taxonomy"] == "分類・階層"
    assert sorted(RELATION_CATEGORY_PRIORITY) == sorted(ALL_KG_RELATION_CATEGORIES)
    assert RELATION_CATEGORY_PRIORITY == (
        "identity", "sequence", "causal", "composition", "taxonomy", "attribute")
    # 表の値は6種か None だけ
    assert set(PREDICATE_CATEGORY.values()) <= set(ALL_KG_RELATION_CATEGORIES) | {None}


def test_every_kg_skeleton_predicate_is_judged():
    """KG の骨格に出る述語は全て表に載っている (札か、判断済みの札なし None)。"""
    from rageval_rag import kg
    predicates = kg.DEPENDENCY_RELATIONS | kg.TAXONOMIC_RELATIONS
    missing = sorted(p for p in predicates if p not in PREDICATE_CATEGORY)
    assert missing == [], f"PREDICATE_CATEGORY に無い述語: {missing}"


@pytest.mark.parametrize("predicate,expected", [
    ("REQUIRES", "attribute"),       # 規範要件が多数派
    ("HAS_STEP", "composition"),     # 科目・構成の列挙
    ("REFERENCES", None),            # 指し示しは札なし
    ("EXCLUDES", "attribute"),
    ("CAUSES", "causal"),
    ("SAME_AS", "identity"),
    ("IS_A", "taxonomy"),
    ("PRECEDES", "sequence"),
    ("SIMILAR_BUT_UNRELATED", None),
    ("UNKNOWN_PREDICATE", None),     # 表に無い述語は札なし
])
def test_predicate_category_lookup(predicate, expected):
    assert predicate_category(predicate) == expected


@pytest.mark.parametrize("obj,expected", [
    ("日本産業規格B八二〇一", "attribute"),
    ("JIS B 8201", "attribute"),
    ("ボイラー構造規格", "attribute"),
    ("技術上の基準", "attribute"),
    ("安全管理規程", "attribute"),
    ("労働安全衛生法", "attribute"),
    ("耐圧試験", "sequence"),
    ("", "sequence"),
])
def test_follows_splits_by_object(obj, expected):
    """FOLLOWS は目的語に準拠の印があれば attribute、無ければ sequence。"""
    assert predicate_category("FOLLOWS", obj) == expected


def test_follows_markers_match_design():
    assert set(FOLLOWS_COMPLIANCE_MARKERS) == {
        "規格", "JIS", "日本産業規格", "基準", "指針", "規程", "規則", "法"}


def test_relation_categories_dedup_in_order_and_skip_unlabeled():
    qa = _qa(edges=[
        _edge("REFERENCES"), _edge("REQUIRES"), _edge("HAS_STEP"),
        _edge("REQUIRES"), _edge("FOLLOWS", "耐圧試験"),
    ])
    assert relation_categories(qa) == ["attribute", "composition", "sequence"]
    assert relation_categories(_qa(with_path=False)) == []


def test_primary_relation_category_uses_priority():
    """主札は経路の札のうち最も特定的なもの (attribute は地の関係で最後)。"""
    qa = _qa(edges=[_edge("REQUIRES"), _edge("HAS_STEP")])
    assert primary_relation_category(qa) == "composition"
    qa = _qa(edges=[_edge("HAS_STEP"), _edge("CAUSES"), _edge("SAME_AS")])
    assert primary_relation_category(qa) == "identity"
    qa = _qa(edges=[_edge("FOLLOWS", "日本産業規格B八二〇一")])
    assert primary_relation_category(qa) == "attribute"


def test_primary_relation_category_prefers_explicit_field():
    """辺を持たない問い用の明示欄が派生より優先する。"""
    qa = _qa(edges=[_edge("REQUIRES")], kg_relation_category="causal")
    assert primary_relation_category(qa) == "causal"
    no_path = _qa(with_path=False, kg_relation_category="identity")
    assert primary_relation_category(no_path) == "identity"


def test_primary_relation_category_none_when_only_unlabeled():
    """札なしの辺だけの問い (おとり・参照だけ) は主札なし。"""
    decoy = _qa(source="kg_decoy",
                edges=[_edge("SIMILAR_BUT_UNRELATED"), _edge("NO_RELATION")])
    assert relation_categories(decoy) == []
    assert primary_relation_category(decoy) is None
    assert primary_relation_category(_qa(with_path=False)) is None
