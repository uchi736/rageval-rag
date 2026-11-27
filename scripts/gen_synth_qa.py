# -*- coding: utf-8 -*-
"""合成コーパス用 QA 生成器: 正解エッジからテンプレートで QA を組み立てる.

生成器 (gen_synth_corpus.py) のテーブルを直接 import して使うので、
問い・答え・根拠のすべてが構造的に正しいことが保証される。
rationale.text はチャンク全文の逐語引用。

出力: data/kg_synth_v2/dataset_kg_synth_v2.jsonl (--out で変更可)

実行: uv run python scripts/gen_synth_qa.py [--out <path>]

経緯:
- 2026-07 v1.0 (synth_qa_v1.0): 77問。出力は data/kg_synth_v1/ (本番ベンチの比較が
  結びついているので以後触らない)。
- 2026-11-13 v2.0 (synth_qa_v2.0, 設計書 kg_poc_design.md 7章):
  - v1 の77問は question / answer / rationale / kg_query_type / kg_novelty / qa_id を
    一字一句変えずに引き継ぎ、全問に kg_path と corpus="synthetic" を足した
    (QAItem は未知の欄を黙って捨てるので、合成の目印は schema の corpus 欄で受ける)。
  - kg_path は生成器の正解辺から決定論的に組む。辺の出典 (source_chunk_id) は
    文書ID+見出しの**前方一致**で一意に引く ('第6条 ' の部分一致は '第26条 ' にも
    当たるので、部分一致は使わない)。終端 (最後の辺の出典) は答えの根拠の文書片。
  - 合成専用の型 set_difference (集合の差) と versioning (版・改正) を足した。
    文書は足さない (足すと graphrag 側の synth_v1 コレクションと合成の KG の作り直しが要る)。
    答えはすべて生成器の表か _ground_truth_edges.json から計算し、人は書き足さない。
  - 生成器由来の食い違い (設計書7章「素材から外すもの」) に当たる文書片・事例は、
    新しい型の素材に使わない。判定は _material_violation の1か所で、当たれば例外で止める。
- 2026-11-14 (点検の指摘の手直し。data/kg_synth_v2 は再生成が要る):
  - 名寄せ B-2 の経路を設計書7章の形 (旧称 -[SAME_AS]→ 正式名 / 正式名 → 事例) に揃えた。
  - 集合の差「用語集 × 台帳」の根拠に台帳の設備の全片を入れた (無いことを根拠で示すため)。
  - 版・改正の I-2 は、同じ是正処置が別の事例にもあるとき答えに事例番号を書かない
    (_corrective_source)。v1 の77問の質問・正解・根拠は変えていない。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Optional

SCRIPTS_DIR = Path(__file__).resolve().parent
ROOT = SCRIPTS_DIR.parent
sys.path.insert(0, str(SCRIPTS_DIR))
from gen_synth_corpus import (  # noqa: E402
    ARTICLES, EQUIPMENT, FORM_SUBJECTS, GLOSSARY, INCIDENTS, PROCEDURE_BOILER_START,
    build_appendices, build_glossary, build_old_regulation,
)

from rageval_rag.tracks.kg_poc import PREDICATE_CATEGORY  # noqa: E402

# チャンクの置き場はリポジトリ直下からの位置で引く (import 元の作業ディレクトリに依らない)
SYNTH_DIR = ROOT / "data" / "chunks_synth"
DEFAULT_OUT = Path("data/kg_synth_v2/dataset_kg_synth_v2.jsonl")
GEN_MODEL = "template-from-ground-truth-edges"
PROMPT_VERSION = "synth_qa_v2.0"
CORPUS = "synthetic"
# 生成時刻は1回だけ取り、generation.generated_at と kg_path.verified_at に同じ値を入れる
GENERATED_AT = datetime.now().isoformat()

# ---------- チャンク読み込みと検索 ----------

CHUNKS: dict[str, list[dict]] = {}
CHUNK_BY_ID: dict[str, dict] = {}
for p in sorted(SYNTH_DIR.glob("SYN*.jsonl")):
    for line in p.read_text(encoding="utf-8").splitlines():
        if line.strip():
            c = json.loads(line)
            CHUNKS.setdefault(c["doc_id"], []).append(c)
            CHUNK_BY_ID[c["chunk_id"]] = c


def chunk_at(doc_id: str, prefix: str) -> dict:
    """文書ID+見出しの前方一致で、チャンクを一意に引く。0件・複数件は例外 (fail-closed)。"""
    hits = [c for c in CHUNKS[doc_id] if c["text"].startswith(prefix)]
    if len(hits) != 1:
        raise KeyError(f"前方一致が一意でない ({len(hits)}件): {doc_id} :: {prefix[:40]}")
    return hits[0]


def find_chunk(doc_id: str, needle: str, *, prefix: bool = False) -> dict:
    """v1 の引き方 (部分一致の最初の1件)。prefix=True なら前方一致で一意に引く。"""
    if prefix:
        return chunk_at(doc_id, needle)
    for c in CHUNKS[doc_id]:
        if needle in c["text"]:
            return c
    raise KeyError(f"chunk not found: {doc_id} :: {needle[:40]}")


def rat(doc_id: str, needle: str, *, prefix: bool = False) -> dict:
    """根拠1件。text はチャンク全文の逐語なので、根拠の文字列は必ず文書片に含まれる。"""
    c = find_chunk(doc_id, needle, prefix=prefix)
    return {"doc_id": doc_id, "chunk_id": c["chunk_id"], "page": None, "text": c["text"]}


# ---------- 正解辺 ----------

GT_REL_PATH = "data/chunks_synth/_ground_truth_edges.json"
_GT = json.loads((SYNTH_DIR / "_ground_truth_edges.json").read_text(encoding="utf-8"))
if _GT["edge_count"] != len(_GT["edges"]):
    raise ValueError(f"正解辺の件数が食い違う: edge_count={_GT['edge_count']} / edges={len(_GT['edges'])}")


def gt_edges(type_: str, **fields) -> list[dict]:
    return [e for e in _GT["edges"]
            if e["type"] == type_ and all(e.get(k) == v for k, v in fields.items())]


def gt_require(type_: str, **fields) -> dict:
    """正解辺に載っていることを確かめる。載っていなければ例外 (表に無いものは通さない)。"""
    hits = gt_edges(type_, **fields)
    if not hits:
        raise KeyError(f"正解辺に無い: {type_} {fields}")
    return hits[0]


# ---------- kg_path (設計書7章) ----------

KG_SNAPSHOT_ID = f"ground_truth@{GT_REL_PATH}(edges={_GT['edge_count']})"
KG_VERIFIER_MODEL = "(ground-truth-edges)"
KG_SOURCE = "kg_covered"
KG_EDGE_REASON = "生成器の正解辺から導出 (含意判定なし)"


def edge(subject: str, predicate: str, obj: str, doc_id: str, prefix: str, *,
         must_contain: tuple[str, ...] = (), verbatim_object: bool = False) -> dict:
    """経路の辺1本。出典は前方一致で一意に引き、述語は関係の種類の表に載るものだけ通す。

    must_contain: 出典の文書片に逐語で含まれるべき文字列 (辺の裏付け)。
    verbatim_object: 目的語そのものが出典に逐語で含まれることも確かめる。
    """
    if predicate not in PREDICATE_CATEGORY:
        raise ValueError(f"関係の種類の表に無い述語: {predicate}")
    c = chunk_at(doc_id, prefix)
    needles = tuple(must_contain) + ((obj,) if verbatim_object else ())
    for s in needles:
        if s not in c["text"]:
            raise ValueError(f"出典に裏付けが無い: {c['chunk_id']} :: {s[:40]}")
    return {"subject": subject, "predicate": predicate, "object": obj,
            "source_chunk_id": c["chunk_id"], "extraction_count": 0,
            "verification_reason": KG_EDGE_REASON}


def _path_text(shape: str, edges: list[dict]) -> str:
    if shape == "star":
        return (f"{edges[0]['subject']} -[{edges[0]['predicate']}]-> "
                f"{{{', '.join(e['object'] for e in edges)}}}")
    parts = [edges[0]["subject"]]
    prev_obj = None
    for e in edges:
        if prev_obj is not None and e["subject"] != prev_obj:
            parts.append(f"/ {e['subject']}")
        parts.append(f"-[{e['predicate']}]-> {e['object']}")
        prev_obj = e["object"]
    return " ".join(parts)


def kg_path(shape: str, edges: list[dict]) -> dict:
    """形ごとの最低条件を確かめて KGPathProvenance 相当の dict を返す。

    chain: 辺1本以上 (単一ファクト対照は1辺)。star: 枝3本以上・中心と述語が全枝で同じ
    (中心 → 各要素)。exclusion: 除外の辺ちょうど1本。
    """
    if not edges:
        raise ValueError("辺が無い")
    if shape == "star":
        if len(edges) < 3:
            raise ValueError(f"星の枝が3本未満: {len(edges)}")
        if len({(e["subject"], e["predicate"]) for e in edges}) != 1:
            raise ValueError("星の中心・述語が枝ごとに違う")
    elif shape == "exclusion":
        if len(edges) != 1:
            raise ValueError(f"除外の辺は1本: {len(edges)}")
    elif shape != "chain":
        raise ValueError(f"表に無い形: {shape}")
    return {
        "snapshot_id": KG_SNAPSHOT_ID,
        "path_text": _path_text(shape, edges),
        "edges": edges,
        "verifier_model": KG_VERIFIER_MODEL,
        "verified_at": GENERATED_AT,
        "source": KG_SOURCE,
        "shape": shape,
    }


def qa_item(question, answer, rationale, *, qt, nov, notes, kg_path):
    # 合成専用の型 (set_difference / versioning) だけが立てる旗は、v1 の5型では
    # すべて偽になるように書く (v1 の77問の診断軸を変えないため)
    return {
        "qa_id": f"synth_{hashlib.sha1(question.encode('utf-8')).hexdigest()[:8]}",
        "question": question,
        "answer": answer,
        "rationale": rationale,
        "category": [], "aspect": [],
        "reasoning_complexity": {
            "multi_step": qt in ("multi_hop", "traceability", "versioning"),
            "quantitative": False,
            "negation": qt in ("negation_exhaustive", "set_difference"),
            "cause_effect": False,
            "comparison": qt in ("set_difference", "versioning"),
            "temporal": nov == "procedural_relation" or qt == "versioning",
            "output_type": "list" if qt in ("aggregation", "set_difference") else "none",
        },
        "retrieval_difficulty": {
            "multi_doc": len({r["doc_id"] for r in rationale}) >= 2,
            "multi_chunk": len(rationale) >= 2,
            "low_locality": len(rationale) >= 2, "remote_reference": len(rationale) >= 2,
            "doc_volume_large": False, "chunk_size_large": False,
            "abstraction_discrepancy": False, "vocabulary_mismatch": nov == "unknown_term",
        },
        "source_structure": {
            "tables_charts": False, "complex_layout": False, "specific_area_ref": True,
            "logical_nesting": True,
            "large_enumeration": qt in ("aggregation", "set_difference"),
            "redundancy": False,
        },
        "explainability": {"evidence_strictness": "hier-ref" if len(rationale) >= 2 else "no-evidence"},
        "retrieval_level": "Hard" if len(rationale) >= 2 else "Easy",
        "answer_level": "Medium" if len(rationale) >= 2 else "Easy",
        "difficulty_rationale": notes,
        "kg_query_type": qt, "kg_novelty": nov,
        "kg_path": kg_path,
        "corpus": CORPUS,
        "generation": {"model": GEN_MODEL, "prompt_version": PROMPT_VERSION,
                       "generated_at": GENERATED_AT},
        "filter_scores": {}, "review_status": "pending",
    }


QAS = []

# ============================================================
# A. 様式 lookup (3ホップ: 条文 → 様式マップ → 様式実体)
#    traceability × unknown_relation
#    経路: 第a条 -[REQUIRES]-> 様式第n号 (第66条/第68条の様式表)
#          様式第n号 -[SUBMITTED_TO]-> 提出先・保存期間 (様式集)。根拠は v1 のまま
# ============================================================

ART_PARAMS = {a: prm for a, _, kind, prm in ARTICLES if kind == "form_ref"}

def form_lookup_qas(plant: str, reg_doc: str, forms_doc: str, article_offset: int, form_offset: int, limit=None):
    out = []
    n = 6 + form_offset
    map_art = 66 + article_offset
    for art in sorted(FORM_SUBJECTS):
        no = n; n += 1
        name, dest, keep = FORM_SUBJECTS[art]
        prm = ART_PARAMS[art]
        a = art + article_offset
        q = (f"{plant}火力発電所で、{prm['subject']}を計画しています。"
             f"実施方法の要求事項と、{prm['record']}の記録に使う様式・提出先・保存期間を教えてください。")
        ans = (f"{prm['action']}こととされています。"
               f"記録は様式第{no}号により作成し、{dest}に提出します。保存期間は{keep}です。")
        r = [
            rat(reg_doc, f"第{a}条 {prm['subject']}は"),
            rat(forms_doc, f"様式第{no}号 記載事項"),
        ]
        gt_require("article_form", doc_id=reg_doc, article=f"第{a}条", form=f"様式第{no}号")
        gt_require("form_detail", doc_id=forms_doc, form=f"様式第{no}号", dest=dest, keep=keep)
        kp = kg_path("chain", [
            edge(f"第{a}条", "REQUIRES", f"様式第{no}号", reg_doc, f"第{map_art}条 ",
                 must_contain=(f"様式第{no}号(第{a}条関係)",)),
            edge(f"様式第{no}号", "SUBMITTED_TO", f"{dest} (保存期間: {keep})",
                 forms_doc, f"様式第{no}号 記載事項",
                 must_contain=(f"提出先: {dest}。", f"保存期間: {keep}。")),
        ])
        out.append(qa_item(q, ans, r, qt="traceability", nov="unknown_relation",
                           notes=f"様式lookup 3ホップ: 第{a}条→様式第{no}号→実体。{plant}", kg_path=kp))
    return out[:limit] if limit else out

QAS += form_lookup_qas("白波", "SYN01_白波_設備保全管理規程", "SYN02_白波_検査様式集", 0, 0)
# 青灘は発電所スコープの取り違えを試す 3 問だけ
QAS += form_lookup_qas("青灘", "SYN09_青灘_設備保全管理規程", "SYN10_青灘_検査様式集", 2, 10, limit=3)

# ============================================================
# B. 名寄せ (unknown_term): 旧称・略称で聞いて正式情報に辿る
#    経路: 旧称 -[SAME_AS]-> 正式名 (用語集) / 正式名 → 台帳・事例
# ============================================================

G_DOC = "SYN03_白波_用語集"
R_DOC = "SYN04_白波_機器台帳"
N_DOC = "SYN05_白波_不適合事例集"
REG = "SYN01_白波_設備保全管理規程"
FORMS = "SYN02_白波_検査様式集"
OLD_DOC = "SYN08_白波_旧版規程_廃止"

# B-1: 旧称 → 正式名称+機器ID (用語集+台帳)
for official, abbr, old in GLOSSARY[:5]:
    eq = next((e for e in EQUIPMENT if e[1] == official), None)
    if not eq:
        continue
    q = f"以前の文書で「{old}」と呼ばれていた設備の、現在の正式名称と機器ID、所属系統を教えてください。"
    ans = f"「{old}」は旧称であり、現行文書では使用しません。正式名称は{official}、機器IDは{eq[0]}、所属系統は{eq[2]}です。"
    r = [rat(G_DOC, f"旧称: {old}"), rat(R_DOC, f"機器ID: {eq[0]}。")]
    gt_require("alias", doc_id=G_DOC, official=official, old=old)
    gt_require("equipment", doc_id=R_DOC, id=eq[0], name=official, system=eq[2])
    kp = kg_path("chain", [
        edge(old, "SAME_AS", official, G_DOC, f"正式名称: {official}。", must_contain=(f"旧称: {old}。",)),
        edge(official, "BELONGS_TO", eq[2], R_DOC, f"機器ID: {eq[0]}。",
             must_contain=(f"正式名称: {official}。", f"所属系統: {eq[2]}。")),
    ])
    QAS.append(qa_item(q, ans, r, qt="multi_hop", nov="unknown_term",
                       notes=f"名寄せ: {old}→{official}→台帳", kg_path=kp))

# B-2: 旧称で不適合を聞く (用語集+事例集)
ALIAS_INCIDENTS = [
    ("三号瓦斯機", "第3ガスタービン発電設備", "NCR-2024-01"),
    ("一号缶水ポンプ", "第1給水ポンプ", "NCR-2023-02"),
    ("非常用発電機", "非常用ディーゼル発電設備", "NCR-2024-02"),
]
for old, official, ncr in ALIAS_INCIDENTS:
    inc = next(i for i in INCIDENTS if i[0] == ncr)
    q = f"{official}で過去に発生した不適合({ncr})の事象と根本原因を教えてください。"
    ans = f"この設備は不適合事例集では旧称・略称の「{inc[1]}」で記載されています。事象は「{inc[2]}」で、原因は{inc[3]}でした。"
    r = [rat(G_DOC, f"旧称: {old}"), rat(N_DOC, f"{ncr}。")]
    gt_require("alias", doc_id=G_DOC, official=official, old=old)
    gt_require("incident", doc_id=N_DOC, ncr=ncr, equipment=inc[1])
    # 事例は旧称で書かれている。経路が繋がるのは事例の表記が用語集の旧称と同じときだけ
    if inc[1] != old:
        raise ValueError(f"事例の対象設備の表記が用語集の旧称と違う: {ncr} {inc[1]} ≠ {old}")
    # 2026-11-14: 設計書7章の形 (旧称 -[SAME_AS]→ 正式名 / 正式名 → 事例) に揃えた。
    # 以前は 正式名 -[SAME_AS]→ 旧称 / 旧称 → 事例 で、B-1・B-3 と向きが逆だった。
    # 設備と事例を結ぶ辺は指し示しだけで、関係の意味は SAME_AS が持つ
    kp = kg_path("chain", [
        edge(old, "SAME_AS", official, G_DOC, f"正式名称: {official}。", must_contain=(f"旧称: {old}。",)),
        edge(official, "SUBJECT_OF", ncr, N_DOC, f"{ncr}。", must_contain=(f"対象設備: {old}。",)),
    ])
    QAS.append(qa_item(q, ans, r, qt="multi_hop", nov="unknown_term",
                       notes=f"名寄せ経由の不適合参照: 事例集は「{inc[1]}」表記", kg_path=kp))

# B-3: 旧称で規程を聞く (用語集+条文)
q = "「ガスリークセンサ」の校正はどのような頻度で行い、警報設定値はどう定められていますか。"
ans = ("「ガスリークセンサ」は燃料ガス漏えい検知装置の旧称です。"
       "校正は検知器ごとに標準ガスにより6か月に1回実施し、警報設定値は爆発下限界の4分の1とします。")
r = [rat(G_DOC, "旧称: ガスリークセンサ"), rat(REG, "第27条 燃料ガス漏えい検知装置の機能点検は")]
_b3 = next(g for g in GLOSSARY if g[2] == "ガスリークセンサ")
gt_require("alias", doc_id=G_DOC, official=_b3[0], old=_b3[2])
_b3_kp = kg_path("chain", [
    edge(_b3[2], "SAME_AS", _b3[0], G_DOC, f"正式名称: {_b3[0]}。", must_contain=(f"旧称: {_b3[2]}。",)),
    edge(_b3[0], "GOVERNED_BY", "第27条", REG, "第27条 ", must_contain=(_b3[0],)),
])
QAS.append(qa_item(q, ans, r, qt="traceability", nov="unknown_term", notes="旧称→正式名→条文",
                   kg_path=_b3_kp))

# ============================================================
# C. 因果 (multi_hop × unknown_relation): 不適合 → 原因 → 関連規程の要求
#    経路は必ず2辺 (1辺だと型の確定が働かない):
#      事例 -[CAUSED_BY]-> 第a条 (事例の文書片) / 第a条 -[REQUIRES]-> 要求 (条文の文書片)
# ============================================================


def causal_path(ncr: str, inc_doc: str, art: int, req: str) -> dict:
    gt_require("incident", doc_id=inc_doc, ncr=ncr, cause_article=f"第{art}条")
    return kg_path("chain", [
        edge(ncr, "CAUSED_BY", f"第{art}条", inc_doc, f"{ncr}。",
             must_contain=(f"設備保全管理規程第{art}条関連",)),
        edge(f"第{art}条", "REQUIRES", req, REG, f"第{art}条 "),
    ])


for ncr, equip, event, cause, art, corrective in INCIDENTS[:6]:
    prm = ART_PARAMS.get(art)
    if prm:
        req = prm["action"]
        needle = f"第{art}条 {prm['subject']}は"
    else:
        plain = {a: p for a, _, k, p in ARTICLES if k in ("plain", "appendix")}
        prm2 = plain[art]
        req = prm2.get("text", prm2.get("subject", ""))[:60]
        needle = f"第{art}条 "
    q = (f"白波火力発電所で「{event}」という不適合が発生しました。"
         f"根本原因は何でしたか。また、原因に関連する保全規程ではどのような実施要求が定められていますか。")
    ans = f"根本原因は、{cause}です。関連する規程の要求は「{req}」です。"
    r = [rat(N_DOC, f"{ncr}。"), rat(REG, needle)]
    QAS.append(qa_item(q, ans, r, qt="multi_hop", nov="unknown_relation",
                       notes=f"因果: {ncr} 原因→第{art}条の要求",
                       kg_path=causal_path(ncr, N_DOC, art, req)))

# ============================================================
# C-bulk. 大量不適合事例からの因果 QA (multi_hop × unknown_relation)
#   事例チャンク(原因) + 条文チャンク(要求の具体値) の 2 単位。
#   答えに条文固有の数値を含めることで条文チャンクを必須化する。
# ============================================================

_BULK_INC = [e for e in _GT["edges"] if e["type"] == "incident" and "part" in e]

# NCR → 原因文/事象 を事例集チャンクから引くためのマップ (チャンク全文が rationale)
def _incident_chunk(ncr, doc_id):
    return rat(doc_id, f"{ncr}。")

# form_ref 条だけ対象 (要求 action が条文チャンクに直接書いてある)
_grouped: dict[int, list] = {}
for e in _BULK_INC:
    art = int(e["cause_article"].replace("第", "").replace("条", ""))
    if art in ART_PARAMS:
        _grouped.setdefault(art, []).append(e)

_bulk_causal = []
for art in sorted(_grouped):
    for e in _grouped[art][:2]:  # 各条から最大2件
        _bulk_causal.append(e)
_bulk_causal = _bulk_causal[:30]

for e in _bulk_causal:
    art = int(e["cause_article"].replace("第", "").replace("条", ""))
    prm = ART_PARAMS[art]
    # 事例チャンク本文から cause を取り出す (チャンク全文を rationale にするので抽出は表示用)
    inc_r = _incident_chunk(e["ncr"], e["doc_id"])
    cause = inc_r["text"].split("原因: ")[1].split("(設備保全管理規程")[0]
    q = (f"白波火力発電所で「{e['event']}」という不適合({e['ncr']})が発生しました。"
         f"根本原因は何でしたか。また、この不適合に関連する保全規程の条文では、"
         f"どのような実施方法・基準が要求されているか具体的に教えてください。")
    ans = (f"根本原因は、{cause}です。"
           f"関連する第{art}条では、{prm['subject']}について「{prm['action']}」ことが要求されています。")
    r = [inc_r, rat(REG, f"第{art}条 {prm['subject']}は")]
    QAS.append(qa_item(q, ans, r, qt="multi_hop", nov="unknown_relation",
                       notes=f"因果(大量): {e['ncr']} 原因→第{art}条の要求",
                       kg_path=causal_path(e["ncr"], e["doc_id"], art, prm["action"])))

# ============================================================
# D. 手順 (procedural_relation)
#    経路: 工程p -[PRECEDES]-> 工程n / 工程n → 条・様式
# ============================================================

P_DOC = "SYN06_白波_ボイラー起動手順書"

# D-1: 前提工程の連鎖。前後は工程n の文書片 (「前提: 工程p」)、答えの工程名は工程p の文書片
for no, name, prereq, form_art in PROCEDURE_BOILER_START:
    if not prereq:
        continue
    pre = next(s for s in PROCEDURE_BOILER_START if s[0] == prereq)
    q = f"ボイラー起動作業で「{name}」に着手する直前に、完了確認が必要な工程は何ですか。"
    ans = f"工程{prereq}「{pre[1]}」の完了確認後でなければ、工程{no}「{name}」に着手してはなりません。"
    r = [rat(P_DOC, f"工程{no}: {name}"), rat(P_DOC, f"工程{prereq}: {pre[1]}")]
    gt_require("precedes", doc_id=P_DOC, before=f"工程{prereq}", after=f"工程{no}")
    kp = kg_path("chain", [
        edge(f"工程{prereq}", "PRECEDES", f"工程{no}", P_DOC, f"工程{no}: ",
             must_contain=(f"前提: 工程{prereq}の完了確認。",)),
        edge(f"工程{prereq}", "HAS_ATTRIBUTE", pre[1], P_DOC, f"工程{prereq}: ", verbatim_object=True),
    ])
    QAS.append(qa_item(q, ans, r, qt="traceability", nov="procedural_relation",
                       notes=f"工程{prereq}→工程{no} の順序依存", kg_path=kp))

# D-2: 工程 → 条文 → 様式 の 3 ホップ (step_article)
for no, name, prereq, form_art in PROCEDURE_BOILER_START:
    if not form_art:
        continue
    fnames = {a: FORM_SUBJECTS[a] for a in FORM_SUBJECTS}
    if form_art in fnames:
        fidx = sorted(FORM_SUBJECTS).index(form_art)
        fno = 6 + fidx
        fname, dest, keep = FORM_SUBJECTS[form_art]
        q = (f"ボイラー起動作業の「{name}」は、どの工程の完了後に実施し、"
             f"確認結果はどの様式に記録して誰に提出しますか。")
        pre2 = next(sname for sno, sname, _, _ in PROCEDURE_BOILER_START if sno == prereq)
        ans = (f"工程{prereq}の完了確認後に工程{no}として実施します。"
               f"確認結果は様式第{fno}号に記録し、{dest}に提出します。")
        r = [
            rat(P_DOC, f"工程{no}: {name}"),
            rat("SYN02_白波_検査様式集", f"様式第{fno}号 記載事項"),
        ]
        gt_require("precedes", doc_id=P_DOC, before=f"工程{prereq}", after=f"工程{no}")
        gt_require("step_article", doc_id=P_DOC, step=f"工程{no}", article=f"第{form_art}条")
        gt_require("article_form", doc_id=REG, article=f"第{form_art}条", form=f"様式第{fno}号")
        gt_require("form_detail", doc_id=FORMS, form=f"様式第{fno}号", dest=dest, keep=keep)
        kp = kg_path("chain", [
            edge(f"工程{prereq}", "PRECEDES", f"工程{no}", P_DOC, f"工程{no}: ",
                 must_contain=(f"前提: 工程{prereq}の完了確認。",)),
            edge(f"工程{no}", "GOVERNED_BY", f"第{form_art}条", P_DOC, f"工程{no}: ",
                 must_contain=(f"第{form_art}条に基づく記録の対象",)),
            edge(f"第{form_art}条", "REQUIRES", f"様式第{fno}号", REG, "第66条 ",
                 must_contain=(f"様式第{fno}号(第{form_art}条関係)",)),
            edge(f"様式第{fno}号", "SUBMITTED_TO", f"{dest} (保存期間: {keep})",
                 FORMS, f"様式第{fno}号 記載事項", must_contain=(f"提出先: {dest}。",)),
        ])
        QAS.append(qa_item(q, ans, r, qt="traceability", nov="procedural_relation",
                           notes=f"工程{no}→第{form_art}条→様式第{fno}号 の3ホップ", kg_path=kp))

# ============================================================
# E. 集約 (aggregation): 中心 → 各要素 (star)
# ============================================================


def _form_star(center: str, forms_doc: str, form_nos: list[int], must: str) -> dict:
    return kg_path("star", [
        edge(center, "APPLIES_TO", f"様式第{no}号", forms_doc, f"様式第{no}号 記載事項",
             must_contain=(must,))
        for no in form_nos
    ])


# E-1: 保存期間 10 年の様式をすべて (様式実体 3 チャンク)
ten_year = [(6 + sorted(FORM_SUBJECTS).index(a), FORM_SUBJECTS[a][0]) for a in sorted(FORM_SUBJECTS) if FORM_SUBJECTS[a][2] == "10年"]
q = "白波火力発電所の記録様式のうち、保存期間が10年と定められているものをすべて挙げてください。"
ans = "、".join(f"様式第{no}号" for no, name in ten_year) + " の3様式です。"
r = [rat("SYN02_白波_検査様式集", f"様式第{no}号 記載事項") for no, name in ten_year]
QAS.append(qa_item(q, ans, r, qt="aggregation", nov="unknown_relation", notes="保存期間10年の様式の集約 (3チャンク)",
                   kg_path=_form_star("保存期間: 10年", FORMS, [no for no, _ in ten_year], "保存期間: 10年。")))

# E-2: 汽力系統の機器一覧 (台帳 4 チャンク)
steam = [e for e in EQUIPMENT if e[2] == "汽力系統"]
q = "白波火力発電所の機器台帳で、汽力系統に属する機器の機器IDをすべて挙げてください。"
ans = "、".join(e[0] for e in steam) + " の4機器です。"
r = [rat(R_DOC, f"機器ID: {e[0]}。") for e in steam]
_e2_kp = kg_path("star", [
    edge("汽力系統", "CONSISTS_OF", e[0], R_DOC, f"機器ID: {e[0]}。", must_contain=("所属系統: 汽力系統。",))
    for e in steam
])
QAS.append(qa_item(q, ans, r, qt="aggregation", nov="unknown_relation", notes="汽力系統の機器集約 (4チャンク)",
                   kg_path=_e2_kp))

# E-3: 提出先が統括責任者の様式 (実体 3 チャンク)
tousei = [(6 + sorted(FORM_SUBJECTS).index(a), FORM_SUBJECTS[a][0]) for a in sorted(FORM_SUBJECTS) if FORM_SUBJECTS[a][1] == "統括責任者"]
q = "白波火力発電所の記録様式のうち、提出先が統括責任者と定められているものをすべて挙げてください。"
ans = "、".join(f"様式第{no}号" for no, name in tousei) + " です。"
r = [rat("SYN02_白波_検査様式集", f"様式第{no}号 記載事項") for no, name in tousei]
QAS.append(qa_item(q, ans, r, qt="aggregation", nov="unknown_relation", notes="提出先=統括責任者の様式の集約",
                   kg_path=_form_star("提出先: 統括責任者", FORMS, [no for no, _ in tousei], "提出先: 統括責任者。")))

# ============================================================
# F. 否定・網羅 (negation_exhaustive): 除外の辺1本 (exclusion)
# ============================================================

# F-1: 旧様式は使えるか (SUPERSEDES)
q = ("現在、ボイラー水圧耐圧試験の記録を旧様式第3号で作成してもよいですか。"
     "使えない場合、現行のどの様式を使うべきかも教えてください。")
ans = ("使えません。旧様式第3号は廃止された旧規程に基づくもので、"
       "現行規程では様式番号が変更されています。"
       "現行はボイラー水圧耐圧試験記録の様式第6号を使用します。")
r = [rat("SYN08_白波_旧版規程_廃止", "旧様式第3号"),
     rat(REG, "第6条 ボイラー設備の耐圧部分の水圧耐圧試験は"),
     rat(REG, "様式第6号(第6条関係)")]
_sup = gt_require("supersedes", doc_id=OLD_DOC)
QAS.append(qa_item(q, ans, r, qt="negation_exhaustive", nov="unknown_relation", notes="改廃 (SUPERSEDES): 旧様式の使用可否",
                   kg_path=kg_path("exclusion", [
                       edge(f"現行規程 {_sup['new']}", "SUPERSEDES", f"旧様式第3号 (旧規程 {_sup['old']})",
                            OLD_DOC, "旧規程第6条に基づく記録は旧様式第3号",
                            must_contain=("現行規程では様式番号が変更されている",)),
                   ])))

# F-2: 使ってはいけない呼称 (用語集)
q = "「排煙脱硝設備」という呼称を現行文書で使用してもよいですか。正式にはどう呼ぶべきですか。"
ans = "使用できません。「排煙脱硝設備」は旧称であり、現行文書では正式名称の脱硝装置(社内略称 SCR-1)を使用します。"
r = [rat(G_DOC, "旧称: 排煙脱硝設備")]
gt_require("alias", doc_id=G_DOC, official="脱硝装置", old="排煙脱硝設備")
QAS.append(qa_item(q, ans, r, qt="negation_exhaustive", nov="unknown_term", notes="旧称の使用禁止 (単一)",
                   kg_path=kg_path("exclusion", [
                       edge("現行文書", "EXCLUDES", "旧称「排煙脱硝設備」", G_DOC, "正式名称: 脱硝装置。",
                            must_contain=("旧称「排煙脱硝設備」は現行文書では使用しない",)),
                   ])))

# F-3: 規程の適用除外
q = "白波火力発電所の設備保全管理規程が適用されない設備はありますか。"
ans = "あります。建屋及び構内道路等の土木建築設備には適用されません。適用対象は機器台帳に登録された発電用設備です。"
r = [rat(REG, "第2条 この規程は")]
QAS.append(qa_item(q, ans, r, qt="negation_exhaustive", nov="unknown_relation", notes="適用除外 (単一)",
                   kg_path=kg_path("exclusion", [
                       edge("設備保全管理規程 (SHK-R-001)", "DOES_NOT_APPLY_TO", "建屋及び構内道路等の土木建築設備",
                            REG, "第2条 ", verbatim_object=True),
                   ])))

# F-4: 準用の読み替え (ガスタービンは 1.4倍でない)
q = ("ガスタービン車室の水圧耐圧試験は、ボイラーと同じ試験圧力・保持時間で実施してよいですか。"
     "異なる場合は正しい条件を教えてください。")
ans = ("同じではありません。ガスタービン車室の水圧耐圧試験はボイラーの規定を準用しますが、"
       "「1.4倍の圧力で30分間」を「1.2倍の圧力で10分間」と読み替えて実施します。")
r = [rat(REG, "第26条 ガスタービン車室の水圧耐圧試験については"),
     rat(REG, "第6条 ボイラー設備の耐圧部分の水圧耐圧試験は")]
_j26 = gt_require("junyou", doc_id=REG, article="第26条", target="第6条")
QAS.append(qa_item(q, ans, r, qt="negation_exhaustive", nov="unknown_relation", notes="準用+読み替え: 1.4倍/30分→1.2倍/10分",
                   kg_path=kg_path("exclusion", [
                       edge(f"第26条の読み替え「{_j26['yomikae_to']}」", "REPLACES",
                            f"第6条の「{_j26['yomikae_from']}」", REG, "第26条 ",
                            must_contain=(f"「{_j26['yomikae_from']}」とあるのは「{_j26['yomikae_to']}」",)),
                   ])))

# ============================================================
# G. 単一ファクト (対照群): 1辺
# ============================================================

SINGLES = [
    ("蒸気タービンの軸振動の警報設定値はいくつですか。",
     "軸振動の警報設定値は125マイクロメートルです (軸受メタル温度は95度)。",
     REG, "第18条 蒸気タービンの軸受温度及び軸振動は"),
    ("脱硝装置の性能試験で維持を確認すべき脱硝効率は何パーセント以上ですか。",
     "脱硝効率80パーセント以上を維持していることを確認します。性能試験は毎年1回実施します。",
     REG, "第35条 脱硝装置の脱硝効率の測定は"),
    ("非常用ディーゼル発電設備の始動所要時間の基準は何秒以内ですか。",
     "始動所要時間は40秒以内であることを確認します。",
     REG, "第41条 非常用ディーゼル発電設備の始動試験は"),
    ("ボイラー給水のpHの管理基準値の範囲を教えてください。",
     "ボイラー給水のpHは8.5以上9.6以下です (缶水は9.0以上9.8以下)。",
     "SYN07_白波_別表集", "別表第1(水質管理基準値表)"),
    ("フェライト系耐熱鋼を過熱器管に使用する場合の使用温度上限は何度ですか。",
     "使用温度上限は580度です。",
     REG, "第5条 ボイラー設備の耐圧部分に使用する材料は"),
]
# 単一ファクトの辺 (根拠の needle → 主語・述語・目的語)。needle は文書片の先頭なので
# そのまま前方一致の見出しに使い、目的語は出典に逐語で含まれることを確かめる
SINGLE_EDGES: dict[str, tuple[str, str, str]] = {
    "第18条 蒸気タービンの軸受温度及び軸振動は": ("蒸気タービンの軸振動の警報設定値", "HAS_ATTRIBUTE", "軸振動125マイクロメートル"),
    "第35条 脱硝装置の脱硝効率の測定は": ("脱硝装置の性能試験", "REQUIRES", "脱硝効率80パーセント以上を維持"),
    "第41条 非常用ディーゼル発電設備の始動試験は": ("非常用ディーゼル発電設備の始動試験", "REQUIRES", "始動所要時間が40秒以内"),
    "別表第1(水質管理基準値表)": ("ボイラー給水", "HAS_ATTRIBUTE", "pH 8.5以上9.6以下"),
    "第5条 ボイラー設備の耐圧部分に使用する材料は": ("過熱器管に使用するフェライト系耐熱鋼", "HAS_ATTRIBUTE", "使用温度上限を580度"),
}
for q, ans, doc, needle in SINGLES:
    s, p_, o = SINGLE_EDGES[needle]
    QAS.append(qa_item(q, ans, [rat(doc, needle)], qt="single_fact", nov="unknown_relation", notes="単一ファクト対照",
                       kg_path=kg_path("chain", [edge(s, p_, o, doc, needle, verbatim_object=True)])))

V1_COUNT = len(QAS)  # ここまでが v1 から引き継いだ77問 (質問・正解・根拠は一字一句同じ)

# ============================================================
# 素材から外すもの (設計書7章, 生成器由来の食い違い)。新しい型 (H, I) の素材だけに掛ける
# ============================================================

AONADA_REG = "SYN09_青灘_設備保全管理規程"
# 青灘の規程は plain 本文をずらさずに使っており、「白波」を名乗る文書片と
# 条番号のずらし漏れ (第50条が「第12条の非破壊検査記録」を指す) がある
AONADA_BROKEN_ARTICLE_PREFIX = "第50条 "

# 用語集の「旧称は○○年以前の文書にのみ使用」の年 (生成器の用語集から引く)
_GLOSSARY_HEADER = build_glossary(G_DOC)[0][0][1]
OLD_NAME_LAST_YEAR = int(re.search(r"旧称は(\d{4})年以前", _GLOSSARY_HEADER).group(1))
OLD_NAMES: tuple[str, ...] = tuple(old for _, _, old in GLOSSARY)

# 別表第2 (定期点検周期表) の本文と、それを引く条 (生成器の別表と正解辺から引く)
_APPENDIX_BLOCKS = dict(build_appendices("SYN07_白波_別表集")[0])
APPENDIX2_TEXT = _APPENDIX_BLOCKS["別表第2"]
APPENDIX2_ARTICLES = frozenset(gt_require("appendix_detail", appendix="別表第2")["articles"])

_INCIDENT_BY_NCR = {e["ncr"]: e for e in _GT["edges"] if e["type"] == "incident"}


def _retention_floor(reg_doc: str) -> int:
    """規程の記録保存の条 (「作成の日からN年間保存」) の N を本文から引く。"""
    hits = [int(m.group(1)) for c in CHUNKS[reg_doc]
            if "検査及び試験の記録は" in c["text"]
            for m in [re.search(r"作成の日から(\d+)年間保存", c["text"])] if m]
    if len(hits) != 1:
        raise ValueError(f"記録保存の条が一意に引けない: {reg_doc} {hits}")
    return hits[0]


# 様式集の「保存期間: N年」が規程の記録保存の年数より短い様式は、どちらが正しいか決まらない
# (例: 白波の様式第8・11・16号は3年、規程第48条は5年)。様式集 → 同じ発電所の規程
RETENTION_FLOOR: dict[str, int] = {
    FORMS: _retention_floor(REG),
    "SYN10_青灘_検査様式集": _retention_floor(AONADA_REG),
}


def _incident_violation(inc: dict) -> Optional[str]:
    """事例が素材から外すものに当たれば理由を、当たらなければ None を返す。"""
    c = chunk_at(inc["doc_id"], f"{inc['ncr']}。")
    year = int(re.match(r"NCR-(\d{4})-", inc["ncr"]).group(1))
    if year > OLD_NAME_LAST_YEAR:
        used = [o for o in OLD_NAMES if o in c["text"]]
        if used:
            return f"{year}年の事例が旧称 {used} を使う (用語集は{OLD_NAME_LAST_YEAR}年以前のみと定める)"
    part = inc.get("part")
    if part and inc["cause_article"] in APPENDIX2_ARTICLES and part not in APPENDIX2_TEXT:
        return f"別表第2に無い部位 ({part}) の周期超過を原因にしている"
    return None


def _material_violation(chunk_id: str) -> Optional[str]:
    """文書片が新しい型の素材に使えなければ理由を返す (fail-closed の判定はここ1か所)。"""
    c = CHUNK_BY_ID.get(chunk_id)
    if c is None:
        return f"合成コーパスに無い文書片: {chunk_id}"
    if c["doc_id"] == AONADA_REG and ("白波" in c["text"]
                                       or c["text"].startswith(AONADA_BROKEN_ARTICLE_PREFIX)):
        return "青灘の規程の食い違い (白波表記・条番号のずらし漏れ)"
    floor = RETENTION_FLOOR.get(c["doc_id"])
    keep = re.search(r"保存期間: (\d+)年。", c["text"]) if floor is not None else None
    if keep and int(keep.group(1)) < floor:
        return f"様式の保存期間{keep.group(1)}年が規程の記録保存 ({floor}年間) より短い"
    m = re.match(r"(NCR-\d{4}-P?\d+)。", c["text"])
    if m and "不適合事例集" in c["doc_id"]:
        return _incident_violation(_INCIDENT_BY_NCR[m.group(1)])
    return None


def _assert_material_ok(qa: dict) -> dict:
    ids = [e["source_chunk_id"] for e in qa["kg_path"]["edges"]] + [r["chunk_id"] for r in qa["rationale"]]
    for cid in dict.fromkeys(ids):
        why = _material_violation(cid)
        if why:
            raise ValueError(f"素材から外すものを使っている ({qa['question'][:30]}…): {cid}: {why}")
    return qa


def _add_new(qa: dict) -> None:
    QAS.append(_assert_material_ok(qa))


# ============================================================
# H. 集合の差 (set_difference, 合成のみ): 母集合を全部集めて条件に当たるものを除く
#    kg_path は star (中心 → 母集合の各要素、出典はその要素の文書片)。
#    根拠は母集合の要素の文書片 (除いたものも含む。差を取るには全部を見る必要がある)
# ============================================================

FORM_FIELD_LABELS = {"dest": "提出先", "keep": "保存期間"}


def _join(items: list[str]) -> str:
    return "、".join(items)


def form_set_difference(plant: str, forms_doc: str, base: tuple[str, str], minus: tuple[str, str]) -> dict:
    """様式集の母集合 (base の欄=値) から minus の欄=値を除いた残り。正解辺 form_detail から計算する。"""
    bf, bv = base
    mf, mv = minus
    if bf == mf:
        raise ValueError("母集合と除く条件が同じ欄")
    universe = gt_edges("form_detail", doc_id=forms_doc, **{bf: bv})
    rest = [e for e in universe if e[mf] != mv]
    if not rest or len(rest) == len(universe):
        raise ValueError(f"差が空か母集合と同じ: {plant} {base} − {minus}")
    bl, ml = FORM_FIELD_LABELS[bf], FORM_FIELD_LABELS[mf]
    q = (f"{plant}火力発電所の記録様式のうち、{bl}が{bv}と定められているものの中で、"
         f"{ml}が{mv}ではない様式をすべて挙げ、それぞれの{ml}も答えてください。")
    ans = (f"{bl}が{bv}の様式は{_join([e['form'] for e in universe])}の{len(universe)}様式です。"
           f"このうち{ml}が{mv}でないのは、"
           f"{_join([f'{e['form']}({ml}: {e[mf]})' for e in rest])}の{len(rest)}様式です。")
    r = [rat(forms_doc, f"{e['form']} 記載事項", prefix=True) for e in universe]
    kp = kg_path("star", [
        edge(f"{bl}: {bv}", "APPLIES_TO", e["form"], forms_doc, f"{e['form']} 記載事項",
             must_contain=(f"{bl}: {bv}。", f"{ml}: {e[mf]}。"))
        for e in universe
    ])
    return qa_item(q, ans, r, qt="set_difference", nov="unknown_relation",
                   notes=(f"集合の差: {plant} {bl}={bv} の様式{len(universe)}件 − {ml}={mv} "
                          f"→ {len(rest)}件 (正解辺 form_detail から計算)"),
                   kg_path=kp)


_add_new(form_set_difference("白波", FORMS, ("dest", "保全部長"), ("keep", "5年")))
# 「保全実施責任者 − 5年」は残りが保存期間3年の様式 (規程の記録保存5年と食い違う) になるので作らない
_add_new(form_set_difference("白波", FORMS, ("keep", "5年"), ("dest", "保全部長")))
# 青灘は様式集 (SYN10) だけを使う。規程 (SYN09) の食い違いに触れない
_add_new(form_set_difference("青灘", "SYN10_青灘_検査様式集", ("dest", "保全部長"), ("keep", "5年")))

# H-5: 旧称のある用語のうち機器台帳に無いもの (用語集 × 台帳)
_registered = {name: eq_id for eq_id, name, *_ in EQUIPMENT}
_glossary_alias = gt_edges("alias", doc_id=G_DOC)
_not_registered = [g for g in _glossary_alias if g["official"] not in _registered]
_is_registered = [g for g in _glossary_alias if g["official"] in _registered]
if not _not_registered or not _is_registered:
    raise ValueError("用語集と台帳の差が空か母集合と同じ")
q = ("白波火力発電所の用語集で旧称が定められている用語のうち、"
     "機器台帳に設備として登録されていないものをすべて挙げ、それぞれの旧称も答えてください。")
ans = (f"用語集で旧称が定められている用語は{len(_glossary_alias)}語です。"
       f"このうち機器台帳に登録された設備({_join([g['official'] for g in _is_registered])})を除く"
       f"{len(_not_registered)}語、"
       f"{_join([f'{g['official']}(旧称: {g['old']})' for g in _not_registered])}が台帳に無い用語です。")
# 根拠: 用語集の旧称つき用語の全片 + 台帳の設備の全片。「台帳に無い」は台帳を全部見ないと
# 言えないので、載っている用語の台帳片だけでは足りない (2026-11-14。以前は5片だけで、
# 根拠から答えを再現できなかった)
r = ([rat(G_DOC, f"正式名称: {g['official']}。", prefix=True) for g in _glossary_alias]
     + [rat(R_DOC, f"機器ID: {eq_id}。", prefix=True) for eq_id, *_ in EQUIPMENT])
_add_new(qa_item(q, ans, r, qt="set_difference", nov="unknown_relation",
                 notes=(f"集合の差: 旧称のある用語{len(_glossary_alias)}語 − 台帳の設備"
                        f"{len(_is_registered)}件 → {len(_not_registered)}語 (正解辺 alias × 台帳の表から計算)"),
                 kg_path=kg_path("star", [
                     edge("白波火力発電所用語集", "DEFINES", g["official"], G_DOC, f"正式名称: {g['official']}。",
                          must_contain=(f"旧称: {g['old']}。",))
                     for g in _glossary_alias
                 ])))

# H-6/H-7: ある機器の事例のうち特定の条に関係しないもの (事例集 全分冊)
# 母集合に素材から外す事例 (旧称の年代・別表第2に無い部位) が1件でも入る機器は使えない
# (除くと母集合が問いの言う集合と食い違う)。旧称・略称を持たない機器だけが候補になる。
_EQ_LABEL_TO_ID: dict[str, str] = {}
for _eq_id, _name, *_ in EQUIPMENT:
    _EQ_LABEL_TO_ID[_eq_id] = _eq_id
    _EQ_LABEL_TO_ID[_name] = _eq_id
for _official, _abbr, _old in GLOSSARY:
    if _official in _registered:
        _EQ_LABEL_TO_ID[_abbr] = _registered[_official]
        _EQ_LABEL_TO_ID[_old] = _registered[_official]


def incident_set_difference(eq_id: str, minus_article: str) -> dict:
    name = next(n for i, n, *_ in EQUIPMENT if i == eq_id)
    universe = [e for e in _GT["edges"]
                if e["type"] == "incident" and _EQ_LABEL_TO_ID.get(e["equipment"]) == eq_id]
    bad = [(e["ncr"], why) for e in universe if (why := _incident_violation(e))]
    if bad:
        raise ValueError(f"{eq_id} の母集合に素材から外す事例がある: {bad}")
    rest = [e for e in universe if e["cause_article"] != minus_article]
    if not rest or len(rest) == len(universe):
        raise ValueError(f"差が空か母集合と同じ: {eq_id} − {minus_article}")
    q = (f"白波火力発電所の不適合事例集(分冊を含む)に記録された{name}({eq_id})の不適合のうち、"
         f"設備保全管理規程{minus_article}に関連しないものをすべて挙げ、それぞれの事象と関連条も答えてください。")
    ans = (f"{name}({eq_id})の不適合は{len(universe)}件記録されています。"
           f"このうち{minus_article}関連の{len(universe) - len(rest)}件を除く{len(rest)}件は、"
           f"{_join([f'{e['ncr']}(事象: {e['event']}、{e['cause_article']}関連)' for e in rest])}です。")
    r = [rat(e["doc_id"], f"{e['ncr']}。", prefix=True) for e in universe]
    kp = kg_path("star", [
        # 設備から事例への辺は指し示し (札なし)。差を決める条は事例の文書片が持つ
        edge(f"{name}({eq_id})", "SUBJECT_OF", e["ncr"], e["doc_id"], f"{e['ncr']}。",
             must_contain=(f"設備保全管理規程{e['cause_article']}関連",))
        for e in universe
    ])
    return qa_item(q, ans, r, qt="set_difference", nov="unknown_relation",
                   notes=(f"集合の差: {eq_id} の事例{len(universe)}件 − {minus_article}関連 "
                          f"→ {len(rest)}件 (正解辺 incident から計算)"),
                   kg_path=kp)


_add_new(incident_set_difference("GT-1", "第29条"))
_add_new(incident_set_difference("FGC-1", "第28条"))

# H-8: 他の条を準用する条のうち、第5条 (材料) 以外を準用するもの
_junyou = gt_edges("junyou", doc_id=REG)
_junyou_rest = [j for j in _junyou if j["target"] != "第5条"]
if not _junyou_rest or len(_junyou_rest) == len(_junyou):
    raise ValueError("準用の差が空か母集合と同じ")
q = ("白波火力発電所の設備保全管理規程で、他の条の規定を準用している条のうち、"
     "第5条以外の条を準用しているものをすべて挙げ、準用先と読み替えの内容も答えてください。")
ans = (f"他の条を準用している条は{_join([j['article'] for j in _junyou])}の{len(_junyou)}条です。"
       f"このうち第5条以外を準用しているのは、"
       f"{_join([f'{j['article']}({j['target']}を準用し、「{j['yomikae_from']}」を「{j['yomikae_to']}」と読み替え)' for j in _junyou_rest])}"
       f"の{len(_junyou_rest)}条です。")
r = [rat(REG, f"{j['article']} ", prefix=True) for j in _junyou]
_add_new(qa_item(q, ans, r, qt="set_difference", nov="unknown_relation",
                 notes=(f"集合の差: 準用規定{len(_junyou)}条 − 第5条の準用 → {len(_junyou_rest)}条 "
                        f"(正解辺 junyou から計算)"),
                 kg_path=kg_path("star", [
                     edge("設備保全管理規程 (SHK-R-001) の準用規定", "HAS_ITEM", j["article"], REG, f"{j['article']} ",
                          must_contain=(f"{j['target']}の規定を準用する",
                                        f"「{j['yomikae_from']}」とあるのは「{j['yomikae_to']}」"))
                     for j in _junyou
                 ])))

# H-9: 汽力系統の機器のうち主要部位にドラムを含まないもの (台帳)
_steam = [e for e in gt_edges("equipment", doc_id=R_DOC) if e["system"] == "汽力系統"]
_steam_rest = [e for e in _steam if "ドラム" not in e["parts"]]
if not _steam_rest or len(_steam_rest) == len(_steam):
    raise ValueError("汽力系統の差が空か母集合と同じ")
q = ("白波火力発電所の機器台帳で汽力系統に属する機器のうち、主要部位にドラムを含まないものの"
     "機器IDと正式名称をすべて挙げてください。")
ans = (f"汽力系統の機器は{_join([e['id'] for e in _steam])}の{len(_steam)}機器です。"
       f"このうち主要部位にドラムを含まないのは、"
       f"{_join([f'{e['id']}({e['name']})' for e in _steam_rest])}の{len(_steam_rest)}機器です。")
r = [rat(R_DOC, f"機器ID: {e['id']}。", prefix=True) for e in _steam]
_add_new(qa_item(q, ans, r, qt="set_difference", nov="unknown_relation",
                 notes=(f"集合の差: 汽力系統{len(_steam)}機器 − 主要部位にドラムを持つもの "
                        f"→ {len(_steam_rest)}機器 (正解辺 equipment から計算)"),
                 kg_path=kg_path("star", [
                     edge("汽力系統", "CONSISTS_OF", e["id"], R_DOC, f"機器ID: {e['id']}。",
                          must_contain=("所属系統: 汽力系統。", f"主要部位: {'、'.join(e['parts'])}。"))
                     for e in _steam
                 ])))

# ============================================================
# I. 版・改正 (versioning, 合成のみ): 旧版・改正・追加基準のうち現に効く規定を見分ける
#    kg_path は chain (旧・改正の文書片 → 現に効く規定の文書片)。終端が現に効く規定。
#    「旧第N条 = 現行第N条」の対応はコーパスに無いので、この前提に頼る問いは作らない
#    (旧様式と現行様式は、番号の衝突と日付だけで見分けさせる)。
# ============================================================

# 旧版規程の廃止日・置き換え先・旧様式の表は、生成器の旧版規程から引く
_OLD_BLOCKS = build_old_regulation(OLD_DOC)[0]
_OLD_HEADER = _OLD_BLOCKS[0][1]
_m = re.search(r"\(旧版 (SHK-R-\d+)\) 制定: \d{4}年。本規程は(\d{4})年(\d{1,2})月(\d{1,2})日"
               r"をもって廃止され、(SHK-R-\d+)に置き換えられた", _OLD_HEADER)
if _m is None:
    raise ValueError("旧版規程の見出しから廃止日を読めない")
OLD_REG, NEW_REG = _m.group(1), _m.group(5)
ABOLISHED = (int(_m.group(2)), int(_m.group(3)), int(_m.group(4)))
ABOLISHED_TEXT = f"{ABOLISHED[0]}年{ABOLISHED[1]}月{ABOLISHED[2]}日"
if (_sup["old"], _sup["new"]) != (OLD_REG, NEW_REG):
    raise ValueError(f"旧版規程の見出しと正解辺 supersedes が食い違う: {_sup}")
OLD_HEADER_PREFIX = _OLD_HEADER[: _OLD_HEADER.index(")") + 1]  # 「…(旧版 SHK-R-000)」まで

# 旧様式第n号 → (旧規程の条, 記録名)
OLD_FORMS: dict[int, tuple[int, str]] = {}
for _sec, _text in _OLD_BLOCKS[1:]:
    _f = re.match(r"旧規程第(\d+)条に基づく記録は旧様式第(\d+)号\(([^)]+)\)により作成", _text)
    if _f is None:
        raise ValueError(f"旧様式の文書片を読めない: {_text[:40]}")
    OLD_FORMS[int(_f.group(2))] = (int(_f.group(1)), _f.group(3))

# 現行様式第n号 → 第a条 (正解辺 article_form、白波)
CURRENT_FORM_ARTICLE: dict[int, int] = {
    int(re.match(r"様式第(\d+)号", e["form"]).group(1)): int(re.match(r"第(\d+)条", e["article"]).group(1))
    for e in gt_edges("article_form", doc_id=REG)
}
# 番号の衝突: 旧様式と現行様式で同じ番号が別の記録を指すもの
COLLIDING_FORM_NOS = sorted(set(OLD_FORMS) & set(CURRENT_FORM_ARTICLE))

# 記録の作成年月 (問いの条件)。廃止日の前と後を1つずつ置き、その位置を廃止日から確かめる
RECORD_BEFORE = (2023, 11)
RECORD_AFTER = (2024, 6)
if not (RECORD_BEFORE + (1,) < ABOLISHED <= RECORD_AFTER + (1,)):
    raise ValueError(f"作成年月が廃止日 {ABOLISHED_TEXT} を挟んでいない")


def _ym(ym: tuple[int, int]) -> str:
    return f"{ym[0]}年{ym[1]}月"


def _form_no_question(ym: tuple[int, int], no: int) -> str:
    return (f"白波火力発電所で{_ym(ym)}に作成された記録に「様式第{no}号」と書かれています。"
            f"これは何の記録ですか。根拠となる規程と条も教えてください。")


def _old_edges(no: int) -> list[dict]:
    oart, oname = OLD_FORMS[no]
    return [
        edge(NEW_REG, "SUPERSEDES", f"{OLD_REG} ({ABOLISHED_TEXT}廃止)", OLD_DOC, OLD_HEADER_PREFIX,
             must_contain=(f"{ABOLISHED_TEXT}をもって廃止",)),
        edge(OLD_REG, "DEFINES", f"旧様式第{no}号 ({oname})", OLD_DOC,
             f"旧規程第{oart}条に基づく記録は旧様式第{no}号", must_contain=(oname,)),
    ]


def versioning_old_form(no: int) -> dict:
    """廃止前の記録の様式番号は旧版規程で読む。終端は旧様式の文書片。"""
    oart, oname = OLD_FORMS[no]
    ans = (f"{_ym(RECORD_BEFORE)}は旧版規程({OLD_REG})が{ABOLISHED_TEXT}に廃止される前なので、"
           f"旧版規程の旧様式第{no}号として読みます。旧規程第{oart}条に基づく{oname}です。")
    r = [rat(OLD_DOC, OLD_HEADER_PREFIX, prefix=True),
         rat(OLD_DOC, f"旧規程第{oart}条に基づく記録は旧様式第{no}号", prefix=True)]
    return qa_item(_form_no_question(RECORD_BEFORE, no), ans, r, qt="versioning", nov="unknown_relation",
                   notes=f"版・改正: {_ym(RECORD_BEFORE)}の記録の様式第{no}号 → 旧版 {OLD_REG} の旧様式 (廃止日で判断)",
                   kg_path=kg_path("chain", _old_edges(no)))


def versioning_current_form(no: int) -> dict:
    """廃止後の記録は現行規程で読む。番号が衝突する旧様式を経て、終端は現行の条の文書片。"""
    oart, oname = OLD_FORMS[no]
    cart = CURRENT_FORM_ARTICLE[no]
    prm = ART_PARAMS[cart]
    ans = (f"{_ym(RECORD_AFTER)}は旧版規程({OLD_REG})が{ABOLISHED_TEXT}に廃止された後なので、"
           f"現行規程({NEW_REG})の様式第{no}号として読みます。"
           f"第{cart}条({prm['subject']})に基づく{prm['record']}の記録です。"
           f"旧様式第{no}号({oname})とは別の記録です。")
    r = [rat(OLD_DOC, OLD_HEADER_PREFIX, prefix=True),
         rat(OLD_DOC, f"旧規程第{oart}条に基づく記録は旧様式第{no}号", prefix=True),
         rat(REG, "第66条 ", prefix=True),
         rat(REG, f"第{cart}条 ", prefix=True)]
    kp = kg_path("chain", _old_edges(no) + [
        edge(f"様式第{no}号", "REFERENCES", f"第{cart}条", REG, "第66条 ",
             must_contain=(f"様式第{no}号(第{cart}条関係)",)),
        edge(f"第{cart}条", "REQUIRES", f"{prm['record']}の記録", REG, f"第{cart}条 ",
             must_contain=(prm["subject"], f"{prm['record']}は、所定の様式により記録")),
    ])
    return qa_item(_form_no_question(RECORD_AFTER, no), ans, r, qt="versioning", nov="unknown_relation",
                   notes=(f"版・改正: {_ym(RECORD_AFTER)}の記録の様式第{no}号 → 現行 {NEW_REG} 第{cart}条 "
                          f"(旧様式第{no}号と番号が衝突)"),
                   kg_path=kp)


for _no in sorted(OLD_FORMS):
    _add_new(versioning_old_form(_no))
for _no in COLLIDING_FORM_NOS:
    _add_new(versioning_current_form(_no))


# I-2: 規程値と、後から是正処置で足された所内基準の差
def _incident_row(ncr: str) -> tuple:
    return next(i for i in INCIDENTS if i[0] == ncr)


def _same_corrective_elsewhere(ncr: str, corrective: str) -> list[str]:
    """同じ是正処置を書いた別の事例の文書片 (合成コーパス全体、素材から外すものも含む)。

    2026-11-14: 大量事例の雛形が手書き事例と同じ是正処置を持つ (放電極の予防基準は
    NCR-2024-03 と NCR-2023-P86、起算点の欄は NCR-2025-01 と NCR-2024-P71)。素材から
    外した文書片も検索では出てくるので、どの事例で設けたかは一意に決まらない。
    """
    own = chunk_at(N_DOC, f"{ncr}。")["chunk_id"]
    return sorted(cid for cid, c in CHUNK_BY_ID.items()
                  if cid != own and f"是正処置: {corrective}" in c["text"])


def _corrective_source(ncr: str, event: str, corrective: str) -> str:
    """答えで是正処置の出どころを言う句。同じ是正処置が他の事例にもあれば事例番号を書かない
    (書くと、別の事例を拾った正しい答えが partial に落ちて versioning の認定を水増しする)。"""
    if _same_corrective_elsewhere(ncr, corrective):
        return "不適合の是正処置"
    return f"{ncr}(事象: {event})の是正処置"


# 電気集じん装置の放電極: 規程は「断線本数5%超で交換」、是正処置で「4%到達で交換計画」の予防基準
_ep_ncr, _ep_eq, _ep_event, _ep_cause, _ep_art, _ep_corr = _incident_row("NCR-2024-03")
_ep_action = ART_PARAMS[_ep_art]["action"]
_ep_rule = next(s for s in _ep_action.split("。") if "断線" in s)
q = ("白波火力発電所の電気集じん装置の放電極は、断線がどの程度まで進んだ時点で、どのような対応を取ることになっていますか。"
     "規程の定めと、後から設けられた所内の基準の両方を教えてください。")
ans = (f"設備保全管理規程第{_ep_art}条は「{_ep_action}」と定めています。"
       f"これに加えて、{_corrective_source(_ep_ncr, _ep_event, _ep_corr)}で「{_ep_corr}」とされました。"
       f"このため現在は、予防基準に到達した時点で交換計画を立案し、規程の基準を超えた場合は交換します。")
_ep_dups = _same_corrective_elsewhere(_ep_ncr, _ep_corr)
r = [rat(REG, f"第{_ep_art}条 ", prefix=True), rat(N_DOC, f"{_ep_ncr}。", prefix=True)]
_add_new(qa_item(q, ans, r, qt="versioning", nov="unknown_relation",
                 notes=(f"版・改正: 第{_ep_art}条の規程値 → {_ep_ncr} の是正処置で足された予防基準"
                        + (f" (同じ是正処置が {', '.join(_ep_dups)} にもあるので答えに事例番号を書かない)"
                           if _ep_dups else "")),
                 kg_path=kg_path("chain", [
                     edge(f"第{_ep_art}条", "REQUIRES", _ep_rule, REG, f"第{_ep_art}条 ", verbatim_object=True),
                     # 予防基準は規程の交換基準を置き換えず、その手前に段を足す (順序の関係)
                     edge(f"{_ep_ncr} の是正処置 (予防基準)", "PRECEDES", _ep_rule, N_DOC, f"{_ep_ncr}。",
                          must_contain=(_ep_corr,)),
                 ])))

# 燃料ガス圧縮機の開放点検記録: 規程制定後の是正処置で様式に起算点の欄が追加された
_fg_ncr, _fg_eq, _fg_event, _fg_cause, _fg_art, _fg_corr = _incident_row("NCR-2025-01")
_FG_SUFFIX = "を様式に明記する欄を追加した"
if not _fg_corr.endswith(_FG_SUFFIX):
    raise ValueError(f"是正処置から追加欄を読めない: {_fg_corr}")
_fg_field = _fg_corr[: -len(_FG_SUFFIX)]
_fg_form = next(no for no, a in CURRENT_FORM_ARTICLE.items() if a == _fg_art)
_fg_prm = ART_PARAMS[_fg_art]
# 「後から追加された」と言えるのは、事例の年が現行規程の制定 (= 旧版の廃止) の年より後のとき
if int(re.match(r"NCR-(\d{4})-", _fg_ncr).group(1)) <= ABOLISHED[0]:
    raise ValueError("起算点欄の追加が現行規程の制定より後と言えない")
q = ("白波火力発電所の燃料ガス圧縮機の開放点検について、実施時期の定めと記録に使う様式番号、"
     "そしてその様式に後から追加された記載欄を教えてください。")
ans = (f"第{_fg_art}条により、{_fg_prm['subject']}は{_fg_prm['action']}こととされ、"
       f"結果は様式第{_fg_form}号に記録します。"
       f"{_corrective_source(_fg_ncr, _fg_event, _fg_corr)}で「{_fg_corr}」とされたため、"
       f"現行の様式第{_fg_form}号には{_fg_field}の欄があります。")
_fg_dups = _same_corrective_elsewhere(_fg_ncr, _fg_corr)
r = [rat(REG, f"第{_fg_art}条 ", prefix=True), rat(REG, "第66条 ", prefix=True),
     rat(N_DOC, f"{_fg_ncr}。", prefix=True)]
_add_new(qa_item(q, ans, r, qt="versioning", nov="unknown_relation",
                 notes=(f"版・改正: 第{_fg_art}条→様式第{_fg_form}号 → {_fg_ncr} の是正処置で欄を追加"
                        + (f" (同じ是正処置が {', '.join(_fg_dups)} にもあるので答えに事例番号を書かない)"
                           if _fg_dups else "")),
                 kg_path=kg_path("chain", [
                     edge(f"第{_fg_art}条", "REQUIRES", _fg_prm["action"], REG, f"第{_fg_art}条 ",
                          verbatim_object=True),
                     edge(f"第{_fg_art}条", "REQUIRES", f"様式第{_fg_form}号", REG, "第66条 ",
                          must_contain=(f"様式第{_fg_form}号(第{_fg_art}条関係)",)),
                     edge(f"様式第{_fg_form}号 ({_fg_field}の欄を追加)", "SUPERSEDES",
                          f"様式第{_fg_form}号 (制定時)", N_DOC, f"{_fg_ncr}。", must_contain=(_fg_corr,)),
                 ])))

# I-3: 準用の読み替えの差 (蒸気タービン車室は圧力だけ、ガスタービン車室は圧力と時間を読み替える)
_j16 = gt_require("junyou", doc_id=REG, article="第16条", target="第6条")
_base_art = int(_j16["target"][1:-1])
_base_action = ART_PARAMS[_base_art]["action"]
for _j in (_j16, _j26):
    if _j["yomikae_from"] not in _base_action:
        raise ValueError(f"読み替え元が準用先の本文に無い: {_j}")
_st_action = _base_action.replace(_j16["yomikae_from"], _j16["yomikae_to"])
_gt_action = _base_action.replace(_j26["yomikae_from"], _j26["yomikae_to"])
if _st_action == _gt_action:
    raise ValueError("読み替えの差が無い")
q = ("白波火力発電所で、蒸気タービン車室の水圧耐圧試験はどの圧力で何分間保持して行いますか。"
     "ガスタービン車室の試験と同じ条件でよいですか。")
ans = (f"同じではありません。蒸気タービン車室は{_j16['article']}で{_j16['target']}を準用し、"
       f"「{_j16['yomikae_from']}」を「{_j16['yomikae_to']}」と読み替えるだけなので、"
       f"{_st_action}こととなります。"
       f"ガスタービン車室は{_j26['article']}で「{_j26['yomikae_from']}」を「{_j26['yomikae_to']}」と"
       f"読み替えるため、{_gt_action}こととなります。")
r = [rat(REG, f"{_j16['target']} ", prefix=True), rat(REG, f"{_j26['article']} ", prefix=True),
     rat(REG, f"{_j16['article']} ", prefix=True)]
_add_new(qa_item(q, ans, r, qt="versioning", nov="unknown_relation",
                 notes=f"版・改正: {_j16['target']}の規定 → {_j26['article']}/{_j16['article']} の読み替えの差",
                 kg_path=kg_path("chain", [
                     edge(_j16["target"], "REQUIRES", _base_action, REG, f"{_j16['target']} ",
                          verbatim_object=True),
                     edge(f"{_j26['article']}の読み替え「{_j26['yomikae_to']}」", "REPLACES",
                          f"{_j26['target']}の「{_j26['yomikae_from']}」", REG, f"{_j26['article']} ",
                          must_contain=(f"「{_j26['yomikae_from']}」とあるのは「{_j26['yomikae_to']}」",)),
                     edge(f"{_j16['article']}の読み替え「{_j16['yomikae_to']}」", "REPLACES",
                          f"{_j16['target']}の「{_j16['yomikae_from']}」", REG, f"{_j16['article']} ",
                          must_contain=(f"「{_j16['yomikae_from']}」とあるのは「{_j16['yomikae_to']}」",)),
                 ])))


def main(argv: Optional[list[str]] = None):
    ap = argparse.ArgumentParser(description="合成コーパスの QA (kg_synth_v2) を正解辺から組み立てる")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT,
                    help=f"出力 JSONL (既定 {DEFAULT_OUT.as_posix()})")
    args = ap.parse_args(argv)

    # 書き出す前に全問をスキーマで検証する (1問でも落ちたら何も書かない)
    from rageval_rag.schema import QAItem
    for qa in QAS:
        QAItem.model_validate(qa)
    ids = [qa["qa_id"] for qa in QAS]
    if len(set(ids)) != len(ids):
        raise ValueError("qa_id が重複している")

    out: Path = args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for qa in QAS:
            f.write(json.dumps(qa, ensure_ascii=False) + "\n")
    print(f"wrote {len(QAS)} QAs to {out} (v1 から {V1_COUNT} 問 + 新規 {len(QAS) - V1_COUNT} 問)")
    print("クエリ型:", dict(Counter(q['kg_query_type'] for q in QAS)))
    print("未知性:", dict(Counter(q['kg_novelty'] for q in QAS)))
    print("経路の形:", dict(Counter(q['kg_path']['shape'] for q in QAS)))
    print("根拠単位数:", dict(Counter(len(q['rationale']) for q in QAS)))


if __name__ == "__main__":
    main()
