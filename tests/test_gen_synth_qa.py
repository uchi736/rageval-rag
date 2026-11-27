"""scripts/gen_synth_qa.py (合成コーパスの問い v2, 設計書7章) の不変条件.

生成器を import するだけで QAS がメモリ上に組み上がる (main を呼ばなければ書き込まない)。
data/chunks_synth は読み取りだけで使い、無ければ全体を skip する。
v1 の77問との一致は data/kg_synth_v1 の JSONL と照らす (無ければその検査だけ skip)。
"""

from __future__ import annotations

import importlib.util
import json
import re
import sys
from collections import Counter
from pathlib import Path

import pytest

from rageval_rag.rag_verify import CERTIFY_BY_TYPE, certify_key
from rageval_rag.schema import QAItem
from rageval_rag.tracks.kg_poc import PREDICATE_CATEGORY, SYNTH_ONLY_QUERY_TYPES, primary_relation_category

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "gen_synth_qa.py"
SYNTH_DIR = ROOT / "data" / "chunks_synth"
V1_PATH = ROOT / "data" / "kg_synth_v1" / "dataset_kg_synth_v1.jsonl"
V1_FROZEN = ("question", "answer", "rationale", "kg_query_type", "kg_novelty", "qa_id")

pytestmark = pytest.mark.skipif(
    not (SYNTH_DIR / "_ground_truth_edges.json").exists(),
    reason="data/chunks_synth が無い (合成コーパス未生成)",
)


@pytest.fixture(scope="module")
def gen():
    sys.path.insert(0, str(SCRIPT.parent))
    spec = importlib.util.spec_from_file_location("gen_synth_qa_under_test", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def items(gen):
    return [QAItem.model_validate(qa) for qa in gen.QAS]


@pytest.fixture(scope="module")
def new_qas(gen):
    return gen.QAS[gen.V1_COUNT:]


def _rat_ids(qa: dict) -> set[str]:
    return {r["chunk_id"] for r in qa["rationale"]}


# ---------------- 全体 ----------------

def test_all_items_validate_and_ids_unique(gen, items):
    assert len(items) == len(gen.QAS)
    ids = [q.qa_id for q in items]
    assert len(set(ids)) == len(ids)


def test_counts_v1_and_new_types(gen):
    assert gen.V1_COUNT == 77
    types = Counter(qa["kg_query_type"] for qa in gen.QAS[gen.V1_COUNT:])
    assert set(types) == set(SYNTH_ONLY_QUERY_TYPES)
    for t in SYNTH_ONLY_QUERY_TYPES:
        assert 6 <= types[t] <= 10, (t, types[t])
    # v1 の範囲には合成専用の型が混ざらない
    assert not any(qa["kg_query_type"] in SYNTH_ONLY_QUERY_TYPES for qa in gen.QAS[: gen.V1_COUNT])


def test_corpus_and_prompt_version(items):
    assert all(q.corpus == "synthetic" for q in items)
    assert {q.generation.prompt_version for q in items} == {"synth_qa_v2.0"}


def test_kg_path_provenance_fields(gen, items):
    n = gen._GT["edge_count"]
    for q in items:
        kp = q.kg_path
        assert kp is not None
        assert kp.snapshot_id == f"ground_truth@data/chunks_synth/_ground_truth_edges.json(edges={n})"
        assert kp.verifier_model == "(ground-truth-edges)"
        assert kp.source == "kg_covered"
        assert all(e.verification_reason == "生成器の正解辺から導出 (含意判定なし)" for e in kp.edges)


def test_default_out_and_main_signature(gen):
    assert gen.DEFAULT_OUT.as_posix() == "data/kg_synth_v2/dataset_kg_synth_v2.jsonl"


# ---------------- v1 の77問は一字一句変えない ----------------

@pytest.mark.skipif(not V1_PATH.exists(), reason="data/kg_synth_v1 の JSONL が無い")
def test_v1_frozen_fields_identical(gen):
    v1 = [json.loads(line) for line in V1_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
    got = gen.QAS[: gen.V1_COUNT]
    assert [q["qa_id"] for q in got] == [q["qa_id"] for q in v1]
    for old, new in zip(v1, got):
        for k in V1_FROZEN:
            assert new[k] == old[k], (old["qa_id"], k)


def test_v1_diagnostic_flags_unchanged_by_new_type_flags(gen):
    # 合成専用の型のために足した旗 (comparison 等) は v1 の5型では立たない
    for qa in gen.QAS[: gen.V1_COUNT]:
        assert qa["reasoning_complexity"]["comparison"] is False


# ---------------- 経路 ----------------

def test_edge_sources_exist_and_predicates_in_table(gen):
    for qa in gen.QAS:
        for e in qa["kg_path"]["edges"]:
            assert e["source_chunk_id"] in gen.CHUNK_BY_ID, e["source_chunk_id"]
            assert e["predicate"] in PREDICATE_CATEGORY, e["predicate"]


def test_rationale_verbatim(gen):
    for qa in gen.QAS:
        for r in qa["rationale"]:
            c = gen.CHUNK_BY_ID[r["chunk_id"]]
            assert c["doc_id"] == r["doc_id"]
            assert r["text"] in c["text"]


def test_terminal_is_answer_evidence(gen):
    """終端 (最後の辺の出典) は答えの根拠に入る。星は全枝の出典が根拠に入る。"""
    for qa in gen.QAS:
        kp = qa["kg_path"]
        ids = _rat_ids(qa)
        if kp["shape"] == "star":
            assert all(e["source_chunk_id"] in ids for e in kp["edges"]), qa["qa_id"]
        else:
            assert kp["edges"][-1]["source_chunk_id"] in ids, qa["qa_id"]


def test_multi_hop_chains_have_two_distinct_sources(gen):
    mh = [qa for qa in gen.QAS if qa["kg_query_type"] == "multi_hop"]
    assert mh
    for qa in mh:
        kp = qa["kg_path"]
        src = [e["source_chunk_id"] for e in kp["edges"]]
        assert kp["shape"] == "chain"
        assert len(src) >= 2 and len(set(src)) == len(src), qa["qa_id"]


def test_causal_paths_are_case_then_article(gen):
    causal = [qa for qa in gen.QAS if qa["difficulty_rationale"].startswith("因果")]
    # 手書き6問 + 大量事例から24問 (v1 の因果30問)。名寄せ以外の multi_hop はすべて因果
    assert len(causal) == sum(1 for qa in gen.QAS[: gen.V1_COUNT]
                              if qa["kg_query_type"] == "multi_hop" and qa["kg_novelty"] == "unknown_relation")
    assert len(causal) == 30
    for qa in causal:
        e1, e2 = qa["kg_path"]["edges"]
        assert (e1["predicate"], e2["predicate"]) == ("CAUSED_BY", "REQUIRES")
        assert e1["object"] == e2["subject"]
        assert "不適合事例集" in gen.CHUNK_BY_ID[e1["source_chunk_id"]]["doc_id"]
        assert gen.CHUNK_BY_ID[e2["source_chunk_id"]]["text"].startswith(e2["subject"] + " ")


def test_shapes_by_type(gen):
    for qa in gen.QAS:
        t, kp = qa["kg_query_type"], qa["kg_path"]
        if t in ("aggregation", "set_difference"):
            assert kp["shape"] == "star"
            assert len({e["source_chunk_id"] for e in kp["edges"]}) == len(kp["edges"])
        elif t == "negation_exhaustive":
            assert kp["shape"] == "exclusion" and len(kp["edges"]) == 1
        elif t == "single_fact":
            assert kp["shape"] == "chain" and len(kp["edges"]) == 1
        elif t == "versioning":
            assert kp["shape"] == "chain" and len(kp["edges"]) >= 2
        else:
            assert kp["shape"] == "chain" and len(kp["edges"]) >= 2


def test_certify_key_in_table(items):
    for q in items:
        assert certify_key(q) in CERTIFY_BY_TYPE


def test_versioning_paths_are_sequence(items):
    vs = [q for q in items if q.kg_query_type == "versioning"]
    assert vs and all(primary_relation_category(q) == "sequence" for q in vs)


# ---------------- 前方一致 ----------------

def test_chunk_at_uses_prefix_not_substring(gen):
    c = gen.chunk_at(gen.REG, "第6条 ")
    assert c["text"].startswith("第6条 ")
    assert not c["text"].startswith("第26条")
    with pytest.raises(KeyError):
        gen.chunk_at(gen.REG, "第")  # 複数件は一意でない


def test_edge_rejects_unknown_predicate(gen):
    with pytest.raises(ValueError):
        gen.edge("a", "NOT_A_PREDICATE", "b", gen.REG, "第6条 ")


def test_kg_path_rejects_bad_star(gen):
    e = gen.edge("x", "APPLIES_TO", "様式第6号", gen.FORMS, "様式第6号 記載事項")
    with pytest.raises(ValueError):
        gen.kg_path("star", [e, e])  # 枝3本未満


# ---------------- 素材から外すもの ----------------

def test_new_types_do_not_use_excluded_material(gen, new_qas):
    for qa in new_qas:
        ids = [e["source_chunk_id"] for e in qa["kg_path"]["edges"]] + list(_rat_ids(qa))
        for cid in ids:
            assert gen._material_violation(cid) is None, (qa["qa_id"], cid)
            assert not cid.startswith(gen.AONADA_REG)


def test_material_guard_detects_known_contradictions(gen):
    # 青灘の規程が白波を名乗る文書片
    aonada_shiranami = [c["chunk_id"] for c in gen.CHUNKS[gen.AONADA_REG] if "白波" in c["text"]]
    assert aonada_shiranami
    assert all(gen._material_violation(cid) for cid in aonada_shiranami)
    # 2024年の事例が旧称 (非常用発電機) を使う
    old_name = gen.chunk_at(gen.N_DOC, "NCR-2024-02。")["chunk_id"]
    assert "旧称" in gen._material_violation(old_name)
    # 別表第2に無い部位 (節炭器) の周期超過を原因にする大量事例
    bad = next(e for e in gen._GT["edges"]
               if e["type"] == "incident" and e.get("part") == "節炭器")
    assert "別表第2" in gen._incident_violation(bad)
    # 様式集の保存期間3年は規程の記録保存 (5年間) と食い違う。5年の様式は使える
    assert gen.RETENTION_FLOOR == {gen.FORMS: 5, "SYN10_青灘_検査様式集": 5}
    assert "保存期間3年" in gen._material_violation(gen.chunk_at(gen.FORMS, "様式第8号 ")["chunk_id"])
    assert gen._material_violation(gen.chunk_at(gen.FORMS, "様式第6号 ")["chunk_id"]) is None


def test_form_set_difference_rejects_retention_conflict(gen):
    # 残りが保存期間3年の様式になる差は素材の食い違いに当たるので止まる
    qa = gen.form_set_difference("白波", gen.FORMS, ("dest", "保全実施責任者"), ("keep", "5年"))
    with pytest.raises(ValueError, match="保存期間3年"):
        gen._assert_material_ok(qa)


def test_incident_set_difference_rejects_contaminated_universe(gen):
    # FWP-1 は旧称を持ち、別表第2に無い部位 (羽根車・ケーシング) の事例もある
    with pytest.raises(ValueError):
        gen.incident_set_difference("FWP-1", "第8条")


# ---------------- 答えは表から計算 ----------------

def test_form_set_difference_matches_generator_table(gen, new_qas):
    # 生成器の表 FORM_SUBJECTS から独立に計算し直して突き合わせる
    arts = sorted(gen.FORM_SUBJECTS)
    forms = {f"様式第{6 + i}号": gen.FORM_SUBJECTS[a] for i, a in enumerate(arts)}
    expect = [f for f, (_, dest, keep) in forms.items() if dest == "保全部長" and keep != "5年"]
    qa = next(q for q in new_qas
              if q["question"].startswith("白波") and "提出先が保全部長と定められている" in q["question"])
    tail = qa["answer"].split("このうち", 1)[1]
    assert re.findall(r"様式第\d+号", tail) == expect
    assert len(qa["rationale"]) == sum(1 for _, d, _k in forms.values() if d == "保全部長")


def test_versioning_dates_straddle_abolition(gen, new_qas):
    assert gen.RECORD_BEFORE + (1,) < gen.ABOLISHED <= gen.RECORD_AFTER + (1,)
    assert gen.COLLIDING_FORM_NOS  # 旧様式と現行様式で番号が衝突するものがある
    olds = [q for q in new_qas if q["kg_query_type"] == "versioning"
            and f"{gen.RECORD_BEFORE[0]}年{gen.RECORD_BEFORE[1]}月" in q["question"]]
    assert len(olds) == len(gen.OLD_FORMS)
    for q in olds:
        no = int(re.search(r"「様式第(\d+)号」", q["question"]).group(1))
        name = gen.OLD_FORMS[no][1]
        assert name in q["answer"]
        # 終端は旧様式の文書片 (旧第N条=現行第N条 の前提に頼らない)
        assert name in gen.CHUNK_BY_ID[q["kg_path"]["edges"][-1]["source_chunk_id"]]["text"]


def test_junyou_versioning_answer_is_computed_replacement(gen, new_qas):
    qa = next(q for q in new_qas if q["question"].startswith("白波火力発電所で、蒸気タービン車室"))
    base = gen.ART_PARAMS[6]["action"]
    assert base.replace("1.4倍", "1.2倍") in qa["answer"]
    assert base.replace("1.4倍の圧力で30分間", "1.2倍の圧力で10分間") in qa["answer"]


# ---------------- 答えをコーパスの本文から独立に計算して突き合わせる (2026-11-14) ----------------
# 以前は答えを照合するテストが H-1 の1問 (それも生成器の表から計算し直すもの) と版の2件だけで、
# 生成器の条件式を反転しても (H-9 の「ドラムを含まない」→「含む」) 全テストが通った。
# ここでは生成器の表を使わず、data/chunks_synth の本文を正規表現で読んで正解を組み直す。

@pytest.fixture(scope="module")
def corpus() -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    for p in sorted(SYNTH_DIR.glob("SYN*.jsonl")):
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                c = json.loads(line)
                out.setdefault(c["doc_id"], []).append(c)
    return out


def _texts(corpus, doc_id: str) -> list[str]:
    return [c["text"] for c in corpus[doc_id]]


def _forms_from_corpus(corpus, doc_id: str) -> dict[str, dict[str, str]]:
    out = {}
    for t in _texts(corpus, doc_id):
        m = re.match(r"(様式第\d+号) 記載事項: .*?提出先: (.+?)。保存期間: (.+?)。", t)
        if m:
            out[m.group(1)] = {"提出先": m.group(2), "保存期間": m.group(3)}
    assert out, doc_id
    return out


def _registry_from_corpus(corpus) -> list[dict[str, str]]:
    out = []
    for t in _texts(corpus, "SYN04_白波_機器台帳"):
        m = re.match(r"機器ID: (.+?)。正式名称: (.+?)。所属系統: (.+?)。.*?主要部位: (.+?)。", t)
        if m:
            out.append({"id": m.group(1), "name": m.group(2), "system": m.group(3),
                        "parts": m.group(4).split("、")})
    assert len(out) >= 10
    return out


def _glossary_from_corpus(corpus) -> list[dict[str, str]]:
    out = []
    for t in _texts(corpus, "SYN03_白波_用語集"):
        m = re.match(r"正式名称: (.+?)。社内略称: (.+?)。旧称: (.+?)。", t)
        if m:
            out.append({"official": m.group(1), "abbr": m.group(2), "old": m.group(3)})
    assert out
    return out


def _tail(answer: str) -> str:
    """答えの「このうち…」以降 (差を取った残りの列挙)。"""
    assert "このうち" in answer
    return answer.split("このうち", 1)[1]


_FORM_DIFF_RE = re.compile(r"^(白波|青灘)火力発電所の記録様式のうち、(提出先|保存期間)が(.+?)と定められているものの中で、"
                           r"(提出先|保存期間)が(.+?)ではない様式")
_FORMS_DOC = {"白波": "SYN02_白波_検査様式集", "青灘": "SYN10_青灘_検査様式集"}


def test_form_set_difference_answers_match_corpus(new_qas, corpus):
    qas = [q for q in new_qas if _FORM_DIFF_RE.match(q["question"])]
    assert len(qas) >= 3
    for qa in qas:
        plant, bf, bv, mf, mv = _FORM_DIFF_RE.match(qa["question"]).groups()
        forms = _forms_from_corpus(corpus, _FORMS_DOC[plant])
        universe = [f for f, d in forms.items() if d[bf] == bv]
        rest = [f for f in universe if forms[f][mf] != mv]
        tail = _tail(qa["answer"])
        assert re.findall(r"様式第\d+号", tail) == rest, qa["qa_id"]
        for f in rest:
            assert f"{f}({mf}: {forms[f][mf]})" in tail, (qa["qa_id"], f)
        head = qa["answer"].split("このうち", 1)[0]
        assert re.findall(r"様式第\d+号", head) == universe, qa["qa_id"]


def _glossary_registry_qa(new_qas) -> dict:
    return next(q for q in new_qas if "用語集で旧称が定められている用語のうち" in q["question"])


def test_glossary_minus_registry_answer_matches_corpus(new_qas, corpus):
    qa = _glossary_registry_qa(new_qas)
    names = {e["name"] for e in _registry_from_corpus(corpus)}
    expect = [g for g in _glossary_from_corpus(corpus) if g["official"] not in names]
    tail = qa["answer"].split("を除く", 1)[1]
    for g in expect:
        assert f"{g['official']}(旧称: {g['old']})" in tail, g
    assert tail.count("(旧称: ") == len(expect)


def test_glossary_minus_registry_rationale_covers_whole_registry(new_qas, corpus):
    """回帰 (2026-11-14): 「台帳に無い」を根拠だけで確かめられるよう、台帳の設備の文書片を
    全部根拠に入れる (以前は台帳に載っている5語の台帳片だけで、残り8片が無かった)。"""
    qa = _glossary_registry_qa(new_qas)
    reg_ids = {c["chunk_id"] for c in corpus["SYN04_白波_機器台帳"] if c["text"].startswith("機器ID: ")}
    assert reg_ids <= _rat_ids(qa)


def _incident_rows(corpus) -> list[dict[str, str]]:
    out = []
    for doc_id, chunks in corpus.items():
        if "不適合事例集" not in doc_id:
            continue
        for c in chunks:
            m = re.match(r"(NCR-\d{4}-P?\d+)。対象設備: ([^(。]+)(?:\(([^)]+)\))?。事象: (.+?)。"
                         r".*?\(設備保全管理規程(第\d+条)関連\)", c["text"])
            if m:
                out.append({"ncr": m.group(1), "label": m.group(2), "event": m.group(4),
                            "article": m.group(5)})
    assert len(out) >= 100
    return out


def test_incident_set_difference_answers_match_corpus(new_qas, corpus):
    reg = _registry_from_corpus(corpus)
    label_to_id = {e["id"]: e["id"] for e in reg} | {e["name"]: e["id"] for e in reg}
    by_name = {e["name"]: e["id"] for e in reg}
    for g in _glossary_from_corpus(corpus):
        if g["official"] in by_name:
            label_to_id[g["abbr"]] = label_to_id[g["old"]] = by_name[g["official"]]
    rows = _incident_rows(corpus)
    pat = re.compile(r"に記録された.+?\((.+?)\)の不適合のうち、設備保全管理規程(第\d+条)に関連しないもの")
    qas = [q for q in new_qas if pat.search(q["question"])]
    assert len(qas) == 2
    for qa in qas:
        eq_id, minus = pat.search(qa["question"]).groups()
        universe = [r for r in rows if label_to_id.get(r["label"]) == eq_id]
        rest = [r for r in universe if r["article"] != minus]
        tail = _tail(qa["answer"])
        assert re.findall(r"NCR-\d{4}-P?\d+", tail) == [r["ncr"] for r in rest], qa["qa_id"]
        for r in rest:
            assert f"{r['ncr']}(事象: {r['event']}、{r['article']}関連)" in tail
        assert f"{len(universe)}件記録" in qa["answer"]


def test_junyou_set_difference_answer_matches_corpus(new_qas, corpus):
    qa = next(q for q in new_qas if "他の条の規定を準用している条のうち" in q["question"])
    jun = []
    for t in _texts(corpus, "SYN01_白波_設備保全管理規程"):
        m = re.match(r"(第\d+条) .*?(第\d+条)の規定を準用する。.*?「(.+?)」とあるのは「(.+?)」", t)
        if m:
            jun.append(m.groups())
    rest = [j for j in jun if j[1] != "第5条"]
    assert rest and len(rest) < len(jun)
    tail = _tail(qa["answer"])
    assert re.findall(r"(第\d+条)\(", tail) == [j[0] for j in rest]
    for art, target, a, b in rest:
        assert f"{art}({target}を準用し、「{a}」を「{b}」と読み替え)" in tail


def test_steam_system_without_drum_answer_matches_corpus(new_qas, corpus):
    """H-9: 汽力系統で主要部位にドラムを含まない機器。条件を反転すると B-1, B-2 になる。"""
    qa = next(q for q in new_qas if "汽力系統に属する機器のうち" in q["question"])
    steam = [e for e in _registry_from_corpus(corpus) if e["system"] == "汽力系統"]
    rest = [e for e in steam if "ドラム" not in e["parts"]]
    tail = _tail(qa["answer"])
    assert re.findall(r"([A-Z]+-\d+)\(", tail) == [e["id"] for e in rest]
    for e in rest:
        assert f"{e['id']}({e['name']})" in tail
    drum = [e["id"] for e in steam if "ドラム" in e["parts"]]
    assert drum and not any(i in tail for i in drum)


def _article66_map(corpus) -> dict[str, str]:
    t = next(x for x in _texts(corpus, "SYN01_白波_設備保全管理規程") if x.startswith("第66条 "))
    return dict(re.findall(r"(様式第\d+号)\((第\d+条)関係\)", t))


def test_current_form_versioning_answers_match_corpus(gen, new_qas, corpus):
    """廃止後の記録の「様式第n号」は現行規程第66条の表で引いた条を答える。"""
    m66 = _article66_map(corpus)
    after = f"{gen.RECORD_AFTER[0]}年{gen.RECORD_AFTER[1]}月"
    qas = [q for q in new_qas if q["kg_query_type"] == "versioning" and after in q["question"]]
    assert qas
    for qa in qas:
        no = re.search(r"「(様式第\d+号)」", qa["question"]).group(1)
        assert f"{m66[no]}(" in qa["answer"], qa["qa_id"]


def _ncr_ids(text: str) -> list[str]:
    return re.findall(r"NCR-\d{4}-P?\d+", text)


def _corrective_dups(corpus, corrective: str) -> list[str]:
    return sorted(c["chunk_id"] for chunks in corpus.values() for c in chunks
                  if f"是正処置: {corrective}" in c["text"])


def test_preventive_standard_versioning_does_not_pin_ambiguous_case(new_qas, corpus):
    """回帰 (2026-11-14): 放電極の予防基準 (4%で交換計画) を新設した事例は NCR-2024-03 と
    NCR-2023-P86 の2件ある。答えが事例番号を名指しすると、別の事例を拾った正しい答えが
    partial に落ちて認定を水増しする。答えは基準の中身だけで決まること。"""
    qa = next(q for q in new_qas if "電気集じん装置の放電極" in q["question"])
    corrective = "断線率4パーセント到達時点で交換計画を立案する予防基準を新設した"
    assert len(_corrective_dups(corpus, corrective)) >= 2   # 前提: 同じ是正処置が2件ある
    assert corrective in qa["answer"]
    reg36 = next(t for t in _texts(corpus, "SYN01_白波_設備保全管理規程") if t.startswith("第36条 "))
    assert "放電極の断線本数が全体の5パーセントを超えた場合は交換する" in reg36
    assert "5パーセントを超えた場合は交換する" in qa["answer"]
    assert _ncr_ids(qa["answer"]) == [], qa["answer"]


def test_added_field_versioning_does_not_pin_ambiguous_case(new_qas, corpus):
    """回帰 (2026-11-14): 起算点の欄を足した是正処置は NCR-2025-01 と NCR-2024-P71 の2件ある。
    答えは欄の名前と様式番号 (第66条の表) で決まり、事例番号を名指ししない。"""
    qa = next(q for q in new_qas if "燃料ガス圧縮機の開放点検" in q["question"])
    corrective = "運転時間の起算点を様式に明記する欄を追加した"
    assert len(_corrective_dups(corpus, corrective)) >= 2
    form = next(f for f, a in _article66_map(corpus).items() if a == "第28条")
    assert form in qa["answer"]
    assert "運転時間の起算点の欄" in qa["answer"]
    assert _ncr_ids(qa["answer"]) == [], qa["answer"]


def test_alias_incident_paths_follow_design_shape(gen):
    """設計書7章: 名寄せの経路は 旧称 -[SAME_AS]→ 正式名 / 正式名 → 台帳・事例 (2026-11-14)。
    以前は B-2 の3問だけ 正式名 -[SAME_AS]→ 旧称 / 旧称 → 事例 と向きが逆だった。"""
    mh_alias = [qa for qa in gen.QAS
                if qa["kg_query_type"] == "multi_hop" and qa["kg_novelty"] == "unknown_term"]
    assert len(mh_alias) == 8
    for qa in mh_alias:
        e1, e2 = qa["kg_path"]["edges"]
        assert e1["predicate"] == "SAME_AS"
        g = gen.CHUNK_BY_ID[e1["source_chunk_id"]]["text"]
        assert f"旧称: {e1['subject']}。" in g and f"正式名称: {e1['object']}。" in g
        assert e2["subject"] == e1["object"], qa["qa_id"]