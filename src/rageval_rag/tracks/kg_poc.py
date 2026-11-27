"""KG-PoC track: 3軸タグ + プロービングによる KG-RAG 評価設計フレーム.

3軸:
- AXIS-1 クエリ型: 7値 (うち set_difference / versioning は合成の雛形でだけ作る)
- AXIS-2 未知性: 3値
- AXIS-3 LLM既知性: 2値 (プロービングで決定)

配分は CLI --mix で明示指定する (未指定なら合成専用の型を除く 5型×3 = 15 セルに等分)。

派生の軸 (QAItem に列を足さず、集計時に関数で出す。設計書 kg_poc_design.md 2〜5章):
- 集計区分 kg_eval_bucket(qa): 型 + 供給系統 (kg_missing / kg_decoy)
- 認定の状態 certification_state(qa): 対象外 / 未適用 / 認定 / 不認定
- 関係の種類 relation_categories(qa) / primary_relation_category(qa): 述語から引く6種
"""

from __future__ import annotations

from typing import Literal, Optional, get_args


# ---------------- AXIS-1 クエリ型 ----------------

KGQueryType = Literal[
    "single_fact",          # 単一ファクト (baseline / 一問一答確認)
    "multi_hop",            # マルチホップ
    "aggregation",          # 一覧・集約 (ベクターRAG弱点)
    "traceability",         # トレーサビリティ (要求→手順→記録の追跡)
    "negation_exhaustive",  # 否定・網羅 (高難度、少数で利く)
    "set_difference",       # 集合の差 (合成の雛形でだけ作る, 2026-11-13)
    "versioning",           # 版・改正 (合成の雛形でだけ作る, 2026-11-13)
]

ALL_KG_QUERY_TYPES: tuple[str, ...] = tuple(get_args(KGQueryType))

# 合成コーパスの生成器の表から決定論的に組む型 (設計書2章・7章)。
# generate の既定配分・--mix と kg-generate の型表には入れない。素材の形
# (母集合の星・旧版→現行の連鎖) を既存 KG から機械的に切り出す仕組みが無く、
# 自由生成させると正解が生成器の表と結びつかないため (2026-11-13)。
SYNTH_ONLY_QUERY_TYPES: tuple[str, ...] = ("set_difference", "versioning")

KG_QUERY_TYPE_LABELS: dict[str, str] = {
    "single_fact":         "単一ファクト",
    "multi_hop":           "マルチホップ",
    "aggregation":         "一覧・集約",
    "traceability":        "トレーサビリティ",
    "negation_exhaustive": "否定・網羅",
    "set_difference":      "集合の差",
    "versioning":          "版・改正",
}

KG_QUERY_TYPE_DESCRIPTIONS: dict[str, str] = {
    "single_fact":         "単一文・一段で答えられるファクト確認 (baseline)",
    "multi_hop":           "複数エンティティ・関係を辿る必要がある質問",
    "aggregation":         "複数箇所にまたがる項目を一覧化・集約する質問",
    "traceability":        "要求→手順→記録のような典型的な追跡 (QMS固有)",
    "negation_exhaustive": "否定条件や網羅性を要求する高難度質問",
    "set_difference":      "母集合の要素を全て集め、条件に当たるものを除いた残りを問う質問 (合成のみ)",
    "versioning":          "旧版・改正・後から足された基準のうち、現に効く規定を見分ける質問 (合成のみ)",
}


# ---------------- AXIS-2 未知性 ----------------

KGNovelty = Literal[
    "unknown_term",         # 未知語: 表記揺れ・社内呼称を正規ノードへ
    "unknown_relation",     # ★主役: LLMが事前学習で持たない関係
    "procedural_relation",  # 手順的関係: precedes/requires/triggers
]

ALL_KG_NOVELTY: tuple[str, ...] = tuple(get_args(KGNovelty))

KG_NOVELTY_LABELS: dict[str, str] = {
    "unknown_term":        "未知語",
    "unknown_relation":    "未知の関係",
    "procedural_relation": "手順的関係",
}

KG_NOVELTY_DESCRIPTIONS: dict[str, str] = {
    "unknown_term":        "事前学習に無い語や表記揺れ。KG のノードに紐づけて解決する",
    "unknown_relation":    "関係そのものが事前学習に無い (★KG導入の最も強い主張根拠)",
    "procedural_relation": "順序・条件・依存。typed-edge (precedes/requires/triggers) で表現",
}


# ---------------- AXIS-3 LLM既知性 (プロービングで決定) ----------------

LLMKnowledge = Literal["known", "unknown"]

ALL_LLM_KNOWLEDGE: tuple[str, ...] = tuple(get_args(LLMKnowledge))

LLM_KNOWLEDGE_LABELS: dict[str, str] = {
    "known":   "既知 (RAG無しでも答えられる)",
    "unknown": "未知 (RAG必須)",
}


# 「主戦場」の概念は廃止。生成時の配分は CLI --mix で明示指定 (もしくは等分)。


# ---------------- 集計区分 (設計書3章, 2026-11-13) ----------------
# おとりは生成時に kg_query_type=negation_exhaustive を借りており、kg_missing は
# multi_hop / single_fact を名乗る。どちらも確かめている力が型と違う
# (おとり = 関係が無いと断る力、kg_missing = 知識グラフの拾いもらし) ので、
# **札は据え置き、集計の軸だけ供給系統を優先する**。札を書き換えないのは、
# スキーマ・qa_id・既存テスト・本番ベンチのデータのハッシュを壊さないため。
# 画面・集計はこの区分で数え、認定表 (rag_verify.CERTIFY_BY_TYPE) もこの区分で引く。

KG_EVAL_SOURCE_BUCKETS: tuple[str, ...] = ("kg_missing", "kg_decoy")

ALL_KG_EVAL_BUCKETS: tuple[str, ...] = ALL_KG_QUERY_TYPES + KG_EVAL_SOURCE_BUCKETS

KG_EVAL_BUCKET_LABELS: dict[str, str] = {
    **KG_QUERY_TYPE_LABELS,
    "kg_missing": "グラフに無い参照",
    "kg_decoy":   "おとり (棄権が正解)",
}


def kg_eval_bucket(qa) -> Optional[str]:
    """集計区分を返す。供給系統 (kg_missing / kg_decoy) が型より優先する。

    - kg_path.source が kg_missing / kg_decoy → その系統名
    - それ以外 → kg_query_type (kg_path の無い手書き・合成も型で数える)
    - 型も無い (一般系統) → None

    schema を import すると循環するので duck typing で読む。
    """
    kp = getattr(qa, "kg_path", None)
    if kp is not None:
        source = getattr(kp, "source", None)
        if source in KG_EVAL_SOURCE_BUCKETS:
            return source
    return getattr(qa, "kg_query_type", None) or None


# ---------------- 認定の状態 (設計書4-2, 2026-11-13) ----------------
# KGPathProvenance.certified の既定 True は「ゲート未適用」でもあるので、
# certified だけを見ると未適用が全部「認定」に見える。状態は必ずこの関数で出す。

CertificationState = Literal["not_applicable", "pending", "certified", "uncertified"]

CERTIFICATION_STATES: tuple[str, ...] = tuple(get_args(CertificationState))

CERTIFICATION_STATE_LABELS: dict[str, str] = {
    "not_applicable": "対象外",
    "pending":        "未適用",
    "certified":      "認定",
    "uncertified":    "不認定",
}


def certification_state(qa) -> str:
    """認定の状態: kg_path 無し → 対象外、理由が空 → 未適用、残りは certified の真偽。"""
    kp = getattr(qa, "kg_path", None)
    if kp is None:
        return "not_applicable"
    if not getattr(kp, "certification_reason", ""):
        return "pending"
    return "certified" if getattr(kp, "certified", False) else "uncertified"


# ---------------- 関係の種類 6種 (設計書5章, 2026-11-13) ----------------
# 述語から機械的に引く。問いの主札は経路の辺の札のうち最も特定的なもの。
# 表に無い述語は札なし (None)。札なしだけの問いは主札なし。
# 偏りの注記: kg-generate の骨格は依存系30種 (kg.DEPENDENCY_RELATIONS) に限るので、
# taxonomy と identity は仕組みのうえで0問になる。これはコーパスの性質ではない。

KGRelationCategory = Literal[
    "taxonomy",     # 分類・階層
    "composition",  # 構成・部分
    "sequence",     # 順序・前後
    "causal",       # 因果・依存
    "identity",     # 同一・別名
    "attribute",    # 属性・条件・責任
]

ALL_KG_RELATION_CATEGORIES: tuple[str, ...] = tuple(get_args(KGRelationCategory))

KG_RELATION_CATEGORY_LABELS: dict[str, str] = {
    "taxonomy":    "分類・階層",
    "composition": "構成・部分",
    "sequence":    "順序・前後",
    "causal":      "因果・依存",
    "identity":    "同一・別名",
    "attribute":   "属性・条件・責任",
}

KG_RELATION_CATEGORY_DESCRIPTIONS: dict[str, str] = {
    "taxonomy":    "ある物が別の物の一種・下位区分であるという関係",
    "composition": "全体と部分、科目や構成要素の列挙の関係",
    "sequence":    "工程の前後、旧版から新版への置き換えのような順序の関係",
    "causal":      "原因と結果、検出・防止・依存の関係",
    "identity":    "同じ物の別名・旧称・正式名の関係",
    "attribute":   "規範上の要件・適用範囲・定義・準拠先など、条件と責任の地の関係",
}

# 述語 → 関係の種類。札なしは None を明示で載せる (表に無い述語も None に倒すが、
# 載っているかどうかで「判断済みの札なし」と「未判断」を見分けられるようにする)。
# 判断の根拠 (Neo4j の原文での使われ方, 2026-11-13 点検):
#   REQUIRES は attribute — 原文の多数派が「〜でなければならない」の規範要件
#   HAS_STEP は composition — 実態は試験科目・講習科目の列挙で順序ではない
#   REFERENCES は札なし — 様式→条・準用元の指し示しで、意味は残りの辺が持つ
#   FOLLOWS は目的語で分ける (predicate_category)。表の値は準拠の印が無いときの既定
PREDICATE_CATEGORY: dict[str, Optional[str]] = {
    # taxonomy (分類・階層)
    "IS_A": "taxonomy",
    "BELONGS_TO": "taxonomy",
    "SUBCLASS_OF": "taxonomy",
    "INSTANCE_OF": "taxonomy",
    # composition (構成・部分)
    "PART_OF": "composition",
    "HAS_PART_OF": "composition",
    "HAS_MAIN_PARTS": "composition",
    "HAS_ITEM": "composition",
    "HAS_STEP": "composition",
    "CONSISTS_OF": "composition",
    # sequence (順序・前後)
    "PRECEDES": "sequence",
    "SUPERSEDES": "sequence",
    "REPLACES": "sequence",
    "NEXT_STEP": "sequence",
    "FOLLOWS": "sequence",          # 目的語に準拠の印があれば attribute (predicate_category)
    # causal (因果・依存)
    "CAUSES": "causal",
    "CAUSED_BY": "causal",
    "AFFECTS": "causal",
    "ENABLES": "causal",
    "PREVENTS": "causal",
    "MITIGATES": "causal",
    "CONTRIBUTES_TO": "causal",
    "DEPENDS_ON": "causal",
    "DETECTS": "causal",
    "DETECTED_BY": "causal",
    # identity (同一・別名)
    "SAME_AS": "identity",
    "ALIAS_OF": "identity",
    "HAS_FORMER_NAME": "identity",
    "OFFICIAL_NAME": "identity",
    # attribute (属性・条件・責任)
    "REQUIRES": "attribute",
    "REQUIRED_FOR": "attribute",
    "APPLIES_TO": "attribute",
    "APPLIES_WHEN": "attribute",
    "DOES_NOT_APPLY_TO": "attribute",
    "DEFINED_BY": "attribute",
    "DEFINES": "attribute",
    "EXCLUDES": "attribute",
    "HAS_ATTRIBUTE": "attribute",
    "BASED_ON": "attribute",
    "CALCULATED_BY": "attribute",
    "MEASURES": "attribute",
    "MEASURED_BY": "attribute",
    "VALIDATES": "attribute",
    "CONTROLS": "attribute",
    "MONITORS": "attribute",
    "PRODUCES": "attribute",
    "PRODUCED_BY": "attribute",
    "USED_FOR": "attribute",
    "SUBMITTED_TO": "attribute",
    "REGISTERS": "attribute",
    "PASSES_THROUGH": "attribute",
    "GOVERNED_BY": "attribute",
    # 札なし (構造辺・指し示し・連想・書誌・おとりの機械語)
    "MENTIONS": None,
    "NEXT": None,
    "HAS_BODY": None,
    "PART_OF_DOCUMENT": None,
    "SUBORDINATE_TO": None,
    "DESCRIBED_IN": None,
    "REFERENCES": None,
    "REFERS_TO": None,
    "RELATED_TO": None,
    "COMPARED_TO": None,
    "SUBJECT_OF": None,
    "INVOLVES": None,
    "AFFILIATED_WITH": None,
    "ISSUED_BY": None,
    "AUTHORED": None,
    "DEVELOPED_BY": None,
    "SIMILAR_BUT_UNRELATED": None,
    "NO_RELATION": None,
}

# FOLLOWS の分け方: 目的語にこの語を含めば準拠 (attribute)、それ以外は順序 (sequence)。
# kg_path は節のラベル (Standard / Process) を持たないための近似。
FOLLOWS_COMPLIANCE_MARKERS: tuple[str, ...] = (
    "規格", "JIS", "日本産業規格", "基準", "指針", "規程", "規則", "法",
)
FOLLOWS_COMPLIANCE_CATEGORY = "attribute"

# 主札の優先順位 (前ほど特定的)。attribute は規範・条件・定義の地の関係で、
# 他の種類が経路にあればそちらが問いの性格を決める。
RELATION_CATEGORY_PRIORITY: tuple[str, ...] = (
    "identity", "sequence", "causal", "composition", "taxonomy", "attribute",
)


def predicate_category(predicate: str, obj: str = "") -> Optional[str]:
    """述語 (と FOLLOWS のときだけ目的語) から関係の種類を引く。表に無ければ None。"""
    if predicate == "FOLLOWS":
        if any(m in (obj or "") for m in FOLLOWS_COMPLIANCE_MARKERS):
            return FOLLOWS_COMPLIANCE_CATEGORY
        return PREDICATE_CATEGORY["FOLLOWS"]
    return PREDICATE_CATEGORY.get(predicate)


def relation_categories(qa) -> list[str]:
    """経路の辺の札を出現順・重複なしで返す (札なしの辺は飛ばす)。"""
    kp = getattr(qa, "kg_path", None)
    if kp is None:
        return []
    out: list[str] = []
    for e in getattr(kp, "edges", None) or []:
        cat = predicate_category(getattr(e, "predicate", ""), getattr(e, "object", ""))
        if cat is not None and cat not in out:
            out.append(cat)
    return out


def primary_relation_category(qa) -> Optional[str]:
    """問いの主札。明示欄 kg_relation_category を優先し、無ければ優先順位の最上位。"""
    explicit = getattr(qa, "kg_relation_category", None)
    if explicit:
        return explicit
    cats = relation_categories(qa)
    if not cats:
        return None
    return min(cats, key=RELATION_CATEGORY_PRIORITY.index)


# ---------------- 区分 (派生ラベル) ----------------
# kg_query_type / kg_novelty / rag_verification / rationale doc 数 から
# 集計時に「本丸 / 監査 / 対照 / 名寄せ / その他」のラベルを派生で出す。
# QAItem には列を追加せず、集計スクリプト側で band(qa) を呼んで貼る。

QABand = Literal["本丸", "監査", "対照", "名寄せ", "その他"]
ALL_BANDS: tuple[str, ...] = tuple(get_args(QABand))

QA_BAND_LABELS: dict[str, str] = {
    "本丸":   "本丸 (両 doc leave-one-out 通過、KG-RAG の主戦場)",
    "監査":   "監査 (片 doc で書けるが traceability/multi_hop 体裁)",
    "対照":   "対照 (vector RAG が解けるべき劣化確認用)",
    "名寄せ": "名寄せ (同一・別名の判定)",
    "その他": "その他 (上記の判定が成立しなかった問い)",
}


def band(qa) -> QABand:
    """QAItem を読んで派生区分ラベルを返す。

    v2.0 で意味条件化:
      1. 本丸: answer_grounding 必須。全 doc を leave-one-out で「単独で sufficient」と
         判定されなかった (= 全 doc が answer に必要) こと。さらにクエリ型が
         traceability か multi_hop、rationale が 2 doc 以上。
         旧 v1 の rv.answer_match==no_match 条件は外し、partial で漏れていた問いも救う。
      2. 監査: 形式上は traceability/multi_hop で 2 doc rationale だが、leave-one-out
         で片 doc が不要と判定された (= 体裁だけ multi-doc) 問い。本丸との重複を排除。
      3. 名寄せ: 未知性が unknown_term (表記揺れ・別名検出)
      4. 対照: クエリ型が single_fact で rag_verify が match (vector RAG が解けることを実証)
      5. その他

    AnswerGrounding が未付与 (= rageval-rag answer-grounding 未実施) の場合は、
    旧 v1 ロジックで暫定判定する (後方互換)。

    QAItem を直接参照すると循環 import になるので duck-typing で扱う。
    """
    rv = getattr(qa, "rag_verification", None)
    ag = getattr(qa, "answer_grounding", None)
    # 根拠単位数: chunk_id があればチャンク単位、無ければ文書単位で数える。
    # 一文書コーパス (モデル就業規則) では離れたチャンク 2 つで本丸条件を満たす。
    rationale_doc_count = (
        len({(r.chunk_id or r.doc_id) for r in qa.rationale}) if qa.rationale else 0
    )
    qt = qa.kg_query_type
    nov = qa.kg_novelty

    if ag is not None and ag.per_doc_sufficient:
        # v2.0 経路: AnswerGrounding で意味条件を判定
        all_docs_required = not any(ag.per_doc_sufficient.values())
        any_doc_unnecessary = any(ag.per_doc_sufficient.values())

        # 本丸: 全 doc 必須 × traceability/multi_hop × 2 doc rationale
        if (
            all_docs_required
            and qt in ("traceability", "multi_hop")
            and rationale_doc_count >= 2
        ):
            return "本丸"
        # 監査: 体裁上は 2 doc 跨ぎだが leave-one-out で片 doc が不要だった
        if (
            any_doc_unnecessary
            and qt in ("traceability", "multi_hop")
            and rationale_doc_count >= 2
        ):
            return "監査"
        # 名寄せ
        if nov == "unknown_term":
            return "名寄せ"
        # 対照
        if qt == "single_fact" and rv is not None and rv.answer_match == "match":
            return "対照"
        return "その他"

    # v1 後方互換: AnswerGrounding 未実施の旧データ
    # 本丸: vector RAG が落とした × 構造を要する型 × 異 doc 跨ぎ
    if (
        rv is not None
        and rv.answer_match == "no_match"
        and qt in ("traceability", "multi_hop")
        and rationale_doc_count >= 2
    ):
        return "本丸"
    # 監査: traceability (本丸条件を満たさないもの)
    if qt == "traceability":
        return "監査"
    # 名寄せ: 未知語の同一性判定
    if nov == "unknown_term":
        return "名寄せ"
    # 対照: 単一ファクトを vector RAG が解けた実証
    if qt == "single_fact" and rv is not None and rv.answer_match == "match":
        return "対照"
    return "その他"
