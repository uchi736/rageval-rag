"""検証済み KG 経路からの QA 生成。"""

from __future__ import annotations

import json
from pathlib import Path

from rageval_rag.generate_kg import generate_from_paths, path_novelty
from rageval_rag.kg import KGPath, PathEdge
from rageval_rag.schema import Chunk, QAItem


def _fixture_path() -> KGPath:
    return KGPath(edges=[
        PathEdge(
            "ポンプA", "REQUIRES", "検査B", ["doc1__c0000"], 3,
            ["ポンプA"], ["検査B"],
        ),
        PathEdge(
            "検査B", "PRODUCES", "記録C", ["doc2__c0000"], 2,
            ["検査B"], ["記録C"],
        ),
    ])


def _write_chunks(directory: Path) -> None:
    directory.mkdir()
    chunks = [
        Chunk(
            chunk_id="doc1__c0000", doc_id="doc1",
            text="ポンプAは、運転開始前に検査Bを必要とする。",
        ),
        Chunk(
            chunk_id="doc2__c0000", doc_id="doc2",
            text="検査Bを実施した場合は、記録Cを作成する。",
        ),
    ]
    (directory / "fixture.jsonl").write_text(
        "".join(c.model_dump_json() + "\n" for c in chunks), encoding="utf-8",
    )


_COMPOSE_OK = {"valid": True,
               "relation": "ポンプAは運転開始前に検査Bを要し、検査Bの実施は記録Cの作成を求める"}


def _generation_result() -> dict:
    return {
        "question": "ポンプAの運転を開始する前の対応を終えた場合、何を作成しますか？",
        # 終端ノード名の復唱だけの回答は _vacuous_answer に弾かれるため、
        # 実質のある文で書く (実運用でもこの形を要求している)。
        "answer": "実施した検査の記録として記録Cを作成する必要があります。",
        "rationale": [
            {
                "doc_id": "doc1", "chunk_id": "doc1__c0000", "page": None,
                "text": "ポンプAは、運転開始前に検査Bを必要とする。",
            },
            {
                "doc_id": "doc2", "chunk_id": "doc2__c0000", "page": None,
                "text": "検査Bを実施した場合は、記録Cを作成する。",
            },
        ],
        "difficulty_rationale": "必要チャンク=2、推論ステップ=2",
    }


def test_generate_from_paths_persists_verified_kg_provenance(tmp_path: Path):
    chunks_dir = tmp_path / "chunks"
    out_dir = tmp_path / "out"
    _write_chunks(chunks_dir)

    output = generate_from_paths(
        [_fixture_path()], chunks_dir, out_dir,
        model="generator", provenance_model="judge", kg_snapshot="snapshot-1",
        llm=lambda **_: _generation_result(),
        compose_llm=lambda **_: _COMPOSE_OK,
        provenance_llm=lambda **_: {
            "entailed": True, "reason": "原文が有向関係を明記している",
        },
        max_items=1,
    )

    qa = QAItem.model_validate_json(output.read_text(encoding="utf-8").strip())
    assert qa.kg_query_type == "multi_hop"
    assert qa.kg_novelty == "procedural_relation"
    assert qa.reasoning_complexity.multi_step is True
    assert qa.retrieval_difficulty.multi_doc is True
    assert qa.explainability.evidence_strictness == "multi-ref"
    assert qa.kg_path is not None
    assert qa.kg_path.snapshot_id == "snapshot-1"
    assert qa.kg_path.verifier_model == "judge"
    assert [e.source_chunk_id for e in qa.kg_path.edges] == [
        "doc1__c0000", "doc2__c0000",
    ]


def test_generate_from_paths_rejects_rationale_outside_verified_support(tmp_path: Path):
    chunks_dir = tmp_path / "chunks"
    out_dir = tmp_path / "out"
    _write_chunks(chunks_dir)
    bad = _generation_result()
    bad["rationale"][1]["chunk_id"] = "not-a-support"

    output = generate_from_paths(
        [_fixture_path()], chunks_dir, out_dir,
        model="generator", provenance_model="judge",
        llm=lambda **_: bad,
        compose_llm=lambda **_: _COMPOSE_OK,
        provenance_llm=lambda **_: {"entailed": True, "reason": "明記"},
    )
    assert output.read_text(encoding="utf-8") == ""


def test_path_novelty_keeps_nonprocedural_dependency_unknown():
    path = KGPath([PathEdge("A", "APPLIES_TO", "B", ["c"], 2)])
    assert path_novelty(path) == "unknown_relation"


def test_generate_from_paths_skips_paths_used_in_existing_batches(tmp_path: Path):
    """追い足し実行が、既存バッチと同じ経路から重複問を作らないこと。"""
    chunks_dir = tmp_path / "chunks"
    out_dir = tmp_path / "out"
    _write_chunks(chunks_dir)

    first = generate_from_paths(
        [_fixture_path()], chunks_dir, out_dir,
        model="generator", provenance_model="judge", kg_snapshot="s",
        llm=lambda **_: _generation_result(),
        compose_llm=lambda **_: _COMPOSE_OK,
        provenance_llm=lambda **_: {"entailed": True, "reason": "明記"},
    )
    assert first.read_text(encoding="utf-8").strip()  # 1問書けた

    calls = []
    second = generate_from_paths(
        [_fixture_path()], chunks_dir, out_dir,
        model="generator", provenance_model="judge", kg_snapshot="s",
        llm=lambda **kw: calls.append(1) or _generation_result(),
        compose_llm=lambda **_: _COMPOSE_OK,
        provenance_llm=lambda **_: {"entailed": True, "reason": "明記"},
    )
    assert second.read_text(encoding="utf-8") == ""   # 同じ経路は使わない
    assert not calls                                   # 生成LLM も呼ばれない


def test_compose_reject_stops_before_qa_generation(tmp_path: Path):
    """段1が不成立と判定した経路は、段2 (QA作成) を呼ばずに捨てられること。"""
    chunks_dir = tmp_path / "chunks"
    out_dir = tmp_path / "out"
    _write_chunks(chunks_dir)

    qa_calls = []
    output = generate_from_paths(
        [_fixture_path()], chunks_dir, out_dir,
        model="generator", provenance_model="judge",
        llm=lambda **kw: qa_calls.append(1) or _generation_result(),
        compose_llm=lambda **_: {"valid": False, "reason": "適用範囲が別の設備"},
        provenance_llm=lambda **_: {"entailed": True, "reason": "明記"},
    )
    assert output.read_text(encoding="utf-8") == ""
    assert not qa_calls   # 段2は呼ばれない


def test_composition_reason_persisted(tmp_path: Path):
    """段1の関係文が kg_path.composition_reason に保存されること。"""
    chunks_dir = tmp_path / "chunks"
    out_dir = tmp_path / "out"
    _write_chunks(chunks_dir)
    output = generate_from_paths(
        [_fixture_path()], chunks_dir, out_dir,
        model="generator", provenance_model="judge", kg_snapshot="s",
        llm=lambda **_: _generation_result(),
        compose_llm=lambda **_: _COMPOSE_OK,
        provenance_llm=lambda **_: {"entailed": True, "reason": "明記"},
    )
    qa = QAItem.model_validate_json(output.read_text(encoding="utf-8").strip())
    assert qa.kg_path.composition_reason == _COMPOSE_OK["relation"]
    assert qa.kg_path.shape == "chain"
    assert "接続根拠" in qa.difficulty_rationale


def test_checks_table_multi_hop_keeps_frozen_rules():
    """凍結: multi_hop の型別検品に中間露出と構造 (終端集中) が入っていること。
    テーブル化で規則が落ちていないかの回帰。"""
    from rageval_rag.generate_kg import CHECKS_BY_TYPE, COMMON_CHECKS
    common_names = [n for n, _ in COMMON_CHECKS]
    assert common_names == ["根拠不適合", "ファイル名露出", "関係文丸写し",
                            "重複根拠", "無内容回答", "造語"]
    mh_names = [n for n, _ in CHECKS_BY_TYPE["multi_hop"]]
    assert "中間露出" in mh_names and "構造" in mh_names


def _write_decoy_chunks(directory: Path) -> None:
    directory.mkdir()
    chunks = [
        Chunk(chunk_id="syn01_alpha__c0000", doc_id="syn01_alpha", position=0,
              text="溶接線の始点から十五メートルごとに検査する。始点及び終端は入念に確認する。"),
        Chunk(chunk_id="syn02_beta__c0000", doc_id="syn02_beta", position=0,
              text="貯蔵設備の周囲には防消火設備を設ける。"),
    ]
    (directory / "fixture.jsonl").write_text(
        "".join(c.model_dump_json() + "\n" for c in chunks), encoding="utf-8")


def test_generate_from_decoys_keeps_reject_reason_intact(tmp_path: Path):
    """回帰 (監査 rank 8): 段1の不成立理由を伏せ字化して保存しないこと。

    旧実装は理由文から「始点」「終端」を無条件に空文字へ置換しており、
    data/kg_decoy_v1 の 4/4 件で composition_reason が
    「からへの関係が成立しない」に壊れたまま出荷されていた。
    """
    from rageval_rag.generate_kg import generate_from_decoys

    chunks_dir = tmp_path / "chunks"
    _write_decoy_chunks(chunks_dir)
    a = Chunk(chunk_id="syn01_alpha__c0000", doc_id="syn01_alpha", position=0,
              text="溶接線の始点から十五メートルごとに検査する。始点及び終端は入念に確認する。")
    b = Chunk(chunk_id="syn02_beta__c0000", doc_id="syn02_beta", position=0,
              text="貯蔵設備の周囲には防消火設備を設ける。")
    reason = "始点と終端に関する溶接の規定と、貯蔵設備の規定に関係は無い"

    out = generate_from_decoys(
        [(a, b, 0.82)], chunks_dir, tmp_path / "out",
        model="gen", provenance_model="judge", kg_snapshot="s",
        compose_llm=lambda **_: {"valid": False, "reason": reason},
        llm=lambda **_: {
            "question": "溶接線の始点から終端までの間隔の定めは、貯蔵設備にも適用されますか。",
            "answer": "適用されない。両文書に関係を示す規定は確認できない。",
            "rationale": [
                {"doc_id": "syn01_alpha", "chunk_id": "syn01_alpha__c0000",
                 "page": None, "text": "溶接線の始点から十五メートルごとに検査する。"},
                {"doc_id": "syn02_beta", "chunk_id": "syn02_beta__c0000",
                 "page": None, "text": "貯蔵設備の周囲には防消火設備を設ける。"},
            ],
            "difficulty_rationale": "類似だが無関係",
        },
    )
    qa = QAItem.model_validate_json(out.read_text(encoding="utf-8").strip())
    assert qa.kg_path.composition_reason == f"(関係なし) {reason}"
    assert "始点" in qa.kg_path.composition_reason
    assert "終端" in qa.kg_path.composition_reason
    assert qa.kg_path.source == "kg_decoy"


def test_find_decoy_pairs_thresholds_are_named_and_logged(capsys):
    """回帰 (監査 rank 10): 3つの閾値が引数で動き、採用値と候補数が記録に残る。"""
    import numpy as np

    from rageval_rag.generate_kg import (
        DECOY_MAX_PER_DOC_PAIR, DECOY_MIN_POSITION_GAP, DECOY_SIM_FLOOR,
        find_decoy_pairs,
    )

    class _Policy:
        def named_reference(self, chunk, doc_id):
            return None

    chunks = [
        Chunk(chunk_id="a__c0000", doc_id="a", position=0, text="甲"),
        Chunk(chunk_id="b__c0000", doc_id="b", position=0, text="乙"),
        Chunk(chunk_id="b__c0001", doc_id="b", position=1, text="丙"),
    ]
    emb = np.array([[1.0, 0.0], [1.0, 0.0], [0.9, 0.4359]])

    pairs = find_decoy_pairs(chunks, emb, _Policy(), {}, top_n=10)
    # 同一文書 (b__c0000 × b__c0001) は位置差 1 < DECOY_MIN_POSITION_GAP で落ちる
    assert {(x.chunk_id, y.chunk_id) for x, y, _ in pairs} == {
        ("a__c0000", "b__c0000"), ("a__c0000", "b__c0001")}
    log = capsys.readouterr().out
    assert f"類似下限={DECOY_SIM_FLOOR}" in log
    assert f"同一文書内の位置差下限={DECOY_MIN_POSITION_GAP}" in log
    assert f"文書対あたり上限={DECOY_MAX_PER_DOC_PAIR}" in log

    # 文書対あたりの上限で削れること
    assert len(find_decoy_pairs(chunks, emb, _Policy(), {},
                                top_n=10, max_per_doc_pair=1)) == 1

    # 目盛りが変わって候補 0 対になったら警告を出す (黙って空ファイルを書かない)
    assert find_decoy_pairs(chunks, emb, _Policy(), {},
                            top_n=10, sim_floor=1.01) == []
    assert "警告: デコイ候補が0対" in capsys.readouterr().out


# ---------- unknown_term = 表記違いの対 (設計書6章, 2026-11-13) ----------
# 旧 apply_term_substitution は qa_id の16進で3割を抽選し、元の問いをその場で書き換えていた。
# 抽選をやめ、元の問いを残して別表記の複製を足す make_term_variant に改めた。

def _variant_base_qa(qa_id: str = "auto_00000009",
                     question: str = "ボイラー則の検査周期を教えてください。") -> QAItem:
    """複製の元にする問い。qa_id の末尾は旧抽選で「外れ」だった値 (9) にしてある。"""
    from datetime import datetime

    from rageval_rag.schema import KGPathEdgeProvenance, KGPathProvenance

    return QAItem(
        qa_id=qa_id, question=question, answer="A",
        rationale=[], reasoning_complexity={}, retrieval_difficulty={},
        source_structure={}, explainability={"evidence_strictness": "multi-ref"},
        retrieval_level="Hard", answer_level="Medium", difficulty_rationale="KG経路: p",
        kg_query_type="negation_exhaustive", kg_novelty="unknown_relation",
        kg_path=KGPathProvenance(
            snapshot_id="s", path_text="p",
            edges=[KGPathEdgeProvenance(
                subject="ボイラー則", predicate="REQUIRES", object="検査",
                source_chunk_id="c1", extraction_count=2, verification_reason="明記")],
            verifier_model="j", verified_at=datetime.now()),
        generation={"model": "m", "prompt_version": "v",
                    "generated_at": datetime.now().isoformat()},
    )


def _variant_path(*, forms=("ボイラー則",), aliases=()) -> KGPath:
    return KGPath(edges=[PathEdge(
        "ボイラー則", "REQUIRES", "検査", ["c1"], 2, list(forms), ["検査"],
        subject_aliases=list(aliases))])


def test_make_term_variant_returns_copy_and_keeps_original():
    import re

    from rageval_rag.generate import _stable_qa_id
    from rageval_rag.generate_kg import make_term_variant

    qa = _variant_base_qa()
    before = qa.model_dump_json()
    variant = make_term_variant(
        qa, _variant_path(aliases=["ボイラー及び圧力容器安全規則"]))

    assert variant is not None
    # 元の問いは1文字も変わらない (旧抽選の外れ値でも複製が作られる)
    assert qa.model_dump_json() == before
    assert qa.kg_novelty == "unknown_relation"
    assert qa.kg_path.term_substitution == {}

    assert variant.question == "ボイラー及び圧力容器安全規則の検査周期を教えてください。"
    assert variant.kg_novelty == "unknown_term"
    assert variant.retrieval_difficulty.vocabulary_mismatch is True
    assert variant.kg_query_type == qa.kg_query_type
    # 2問目の qa_id は別物で auto_<16進8桁> の形 (置き換えた質問・同じ根拠・同じ型で計算)
    assert variant.qa_id != qa.qa_id
    assert re.fullmatch(r"auto_[0-9a-f]{8}", variant.qa_id)
    assert variant.qa_id == _stable_qa_id(
        variant.question, [Chunk(chunk_id="c1", doc_id="", text="")],
        "negation_exhaustive")
    assert variant.kg_path.term_substitution == {
        "canonical": "ボイラー則",
        "used": "ボイラー及び圧力容器安全規則",
        "base_qa_id": "auto_00000009",
        "base_novelty": "unknown_relation",
    }
    # 正解・根拠・経路は同じ
    assert variant.answer == qa.answer
    assert variant.kg_path.edges == qa.kg_path.edges
    assert variant.kg_path.path_text == qa.kg_path.path_text
    assert "[unknown_term]" in variant.difficulty_rationale
    assert "auto_00000009" in variant.difficulty_rationale
    # 深い複製なので、複製をいじっても元に響かない
    variant.kg_path.edges[0].subject = "x"
    assert qa.kg_path.edges[0].subject == "ボイラー則"


def test_make_term_variant_uses_aliases_only():
    from rageval_rag.generate_kg import make_term_variant

    # aliases 由来 (subject_forms は正規表記だけ = 現行 KG の実態)
    v1 = make_term_variant(_variant_base_qa(), _variant_path(aliases=["汽缶則"]))
    assert v1 is not None and v1.kg_path.term_substitution["used"] == "汽缶則"
    # 回帰 (2026-11-14): 設計書6章は別表記の取り出し元を aliases に限る。
    # surface_forms 由来の subject_forms は候補にしない
    assert make_term_variant(
        _variant_base_qa(), _variant_path(forms=["ボイラー則", "汽缶則"])) is None
    # 候補が複数なら sorted で決定論的に1つ (入力の並びに依らない)
    a = make_term_variant(_variant_base_qa(), _variant_path(aliases=["汽缶則", "ボ則"]))
    b = make_term_variant(_variant_base_qa(), _variant_path(aliases=["ボ則", "汽缶則"]))
    expected = sorted(["汽缶則", "ボ則"])[0]
    assert a.kg_path.term_substitution["used"] == expected
    assert b.kg_path.term_substitution["used"] == expected


def test_make_term_variant_none_when_conditions_fail():
    from rageval_rag.generate_kg import make_term_variant

    # 別表記が無い
    assert make_term_variant(_variant_base_qa(), _variant_path()) is None
    # 正規表記が質問に逐語で出ない
    assert make_term_variant(
        _variant_base_qa(question="汽缶の検査周期を教えてください。"),
        _variant_path(aliases=["汽缶則"])) is None
    # 正規化 (空白除去) で同じになる
    assert make_term_variant(
        _variant_base_qa(), _variant_path(aliases=["ボイラー 則"])) is None
    # 包含関係 (置き換えても正規表記が質問に残る/検索語が変わらない)
    assert make_term_variant(
        _variant_base_qa(), _variant_path(aliases=["ボイラー則等"])) is None
    assert make_term_variant(
        _variant_base_qa(), _variant_path(aliases=["ボイラー"])) is None
    # kg_path が無い問い、すでに複製である問いからは作らない
    no_path = _variant_base_qa()
    no_path.kg_path = None
    assert make_term_variant(no_path, _variant_path(aliases=["汽缶則"])) is None
    first = make_term_variant(_variant_base_qa(), _variant_path(aliases=["汽缶則"]))
    first.question = "ボイラー則と汽缶則"
    assert make_term_variant(first, _variant_path(aliases=["汽缶則"])) is None


def test_make_term_variant_ignores_glyph_only_differences():
    """回帰 (2026-11-14): 全角英数・ダッシュの字形だけが違う別表記は表記違いの対にしない。

    rag_verify の BM25 は NFKC を掛けてから語を切るので、字形違いの複製は元の問いと
    同じ語の並びになり、対の差 (名寄せの効き) が出ない。旧実装は surface_forms 由来の
    日本産業規格Z9902→日本産業規格Ｚ９９０２ のような複製を unknown_term として出していた。
    """
    from rageval_rag.generate_kg import make_term_variant

    def _qa(canonical: str):
        qa = _variant_base_qa(question=f"{canonical}に定める方法で何を行うか。")
        qa.kg_path.edges[0].subject = canonical
        return qa

    def _path(canonical: str, *, forms=(), aliases=()):
        return KGPath(edges=[PathEdge(
            canonical, "REQUIRES", "検査", ["c1"], 2, [canonical, *forms], ["検査"],
            subject_aliases=list(aliases))])

    for canonical, glyph in (("日本産業規格Z9902", "日本産業規格Ｚ９９０２"),
                             ("日本産業規格G三四四四", "日本産業規格Ｇ三四四四"),
                             ("合金ー鍛造品", "合金―鍛造品")):
        # surface_forms 由来でも aliases 由来でも作らない
        assert make_term_variant(_qa(canonical), _path(canonical, forms=[glyph])) is None
        assert make_term_variant(_qa(canonical), _path(canonical, aliases=[glyph])) is None


def _paired_path(alias: str) -> KGPath:
    path = _fixture_path()
    path.edges[0].subject_aliases = [alias]
    return path


def test_generate_from_paths_writes_base_and_variant_pair(tmp_path: Path, capsys):
    chunks_dir = tmp_path / "chunks"
    _write_chunks(chunks_dir)
    output = generate_from_paths(
        [_paired_path("Aポンプ")], chunks_dir, tmp_path / "out",
        model="generator", provenance_model="judge", kg_snapshot="s",
        llm=lambda **_: _generation_result(),
        compose_llm=lambda **_: _COMPOSE_OK,
        provenance_llm=lambda **_: {"entailed": True, "reason": "明記"},
        max_items=1,   # 複製は max_items に数えない
    )
    lines = output.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    base, variant = (QAItem.model_validate_json(x) for x in lines)
    assert base.question == _generation_result()["question"]
    assert base.kg_novelty == "procedural_relation"
    assert base.kg_path.term_substitution == {}
    assert variant.question.startswith("Aポンプの運転")
    assert variant.kg_novelty == "unknown_term"
    assert variant.kg_query_type == base.kg_query_type == "multi_hop"
    assert variant.kg_path.term_substitution["base_qa_id"] == base.qa_id
    assert variant.kg_path.term_substitution["base_novelty"] == "procedural_relation"
    assert variant.qa_id != base.qa_id
    assert "wrote 1 QAs (+ 表記違いの複製 1)" in capsys.readouterr().out


def test_generate_from_paths_drops_only_variant_failing_stage3(tmp_path: Path, capsys):
    """複製にも段3を掛け直す。別表記が中間ノード (検査B) を含むと中間露出で落ち、
    元の問いだけが残る。"""
    chunks_dir = tmp_path / "chunks"
    _write_chunks(chunks_dir)
    output = generate_from_paths(
        [_paired_path("検査B対象ポンプ")], chunks_dir, tmp_path / "out",
        model="generator", provenance_model="judge", kg_snapshot="s",
        llm=lambda **_: _generation_result(),
        compose_llm=lambda **_: _COMPOSE_OK,
        provenance_llm=lambda **_: {"entailed": True, "reason": "明記"},
    )
    lines = output.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    base = QAItem.model_validate_json(lines[0])
    assert base.kg_novelty == "procedural_relation"
    log = capsys.readouterr().out
    assert "表記違いの複製を捨てる" in log and "中間露出" in log
    assert "wrote 1 QAs (+ 表記違いの複製 0)" in log


# ---------- 複製は max_items に数えない (設計書6章) を止まる位置で見分ける (2026-11-14) ----------

def _distinct_paired_paths(n: int) -> list[KGPath]:
    """as_text の違う連鎖 n 本 (2辺目の述語だけ変える)。どれも始点に別表記がある。"""
    preds = ["PRODUCES", "REQUIRES", "PRODUCED_BY", "VALIDATES"][:n]
    out = []
    for p in preds:
        path = _paired_path("Aポンプ")
        path.edges[1].predicate = p
        out.append(path)
    return out


def test_generate_from_paths_max_items_counts_only_base_questions(tmp_path: Path, capsys):
    """素材2本以上で止まる位置を見る。複製も数える形に戻ると max_items=2 で2行になる。"""
    chunks_dir = tmp_path / "chunks"
    _write_chunks(chunks_dir)
    for max_items, expected in ((1, 2), (2, 4)):
        output = generate_from_paths(
            _distinct_paired_paths(3), chunks_dir, tmp_path / f"out{max_items}",
            model="generator", provenance_model="judge", kg_snapshot="s",
            llm=lambda **_: _generation_result(),
            compose_llm=lambda **_: _COMPOSE_OK,
            provenance_llm=lambda **_: {"entailed": True, "reason": "明記"},
            max_items=max_items,
        )
        lines = output.read_text(encoding="utf-8").splitlines()
        assert len(lines) == expected, max_items
        rows = [QAItem.model_validate_json(x) for x in lines]
        assert sum(1 for q in rows if not q.kg_path.term_substitution) == max_items
        assert f"wrote {max_items} QAs (+ 表記違いの複製 {max_items})" in capsys.readouterr().out


# ---------- 複製の語彙漏れ検品 (BM25) を実際に通す (2026-11-14) ----------

_FILLER_N = 55   # MIN_CORPUS_FOR_LEAK_CHECK (50) を超える大きさにする


def _write_large_chunks(directory: Path, *, terminal_extra: str = "") -> None:
    """経路の2片 + 埋め草。埋め草は元の質問と共通の語を多く持ち、BM25 で終端より上に来る。"""
    directory.mkdir()
    chunks = [
        Chunk(chunk_id="doc1__c0000", doc_id="doc1",
              text="ポンプAは、運転開始前に検査Bを必要とする。"),
        Chunk(chunk_id="doc2__c0000", doc_id="doc2",
              text="検査Bを実施した場合は、記録Cを作成する。" + terminal_extra),
    ] + [
        Chunk(chunk_id=f"fill{i:03d}__c0000", doc_id=f"fill{i:03d}",
              text=f"設備{i}の運転を開始する前の対応を終えた場合に何を作成しますかを定める。")
        for i in range(_FILLER_N)
    ]
    (directory / "fixture.jsonl").write_text(
        "".join(c.model_dump_json() + "\n" for c in chunks), encoding="utf-8")


def test_generate_from_paths_variant_gets_bm25_leak_check(tmp_path: Path, capsys):
    """別表記が終端の文書片に逐語で出て BM25 で直撃できる複製は、語彙漏れで落ちる。

    元の問いは終端に届かないので通る。_emit_term_variant に bm25 / chunk_row が
    渡らなくなると、複製が検品を素通りして2行になる。
    """
    from rageval_rag.generate_kg import MIN_CORPUS_FOR_LEAK_CHECK
    assert _FILLER_N + 2 >= MIN_CORPUS_FOR_LEAK_CHECK
    chunks_dir = tmp_path / "chunks"
    _write_large_chunks(chunks_dir, terminal_extra="対象は給水用揚水機とする。")
    output = generate_from_paths(
        [_paired_path("給水用揚水機")], chunks_dir, tmp_path / "out",
        model="generator", provenance_model="judge", kg_snapshot="s",
        llm=lambda **_: _generation_result(),
        compose_llm=lambda **_: _COMPOSE_OK,
        provenance_llm=lambda **_: {"entailed": True, "reason": "明記"},
    )
    lines = output.read_text(encoding="utf-8").splitlines()
    log = capsys.readouterr().out
    assert "語彙漏れ検品を省略" not in log
    assert len(lines) == 1, log
    assert QAItem.model_validate_json(lines[0]).kg_path.term_substitution == {}
    assert "表記違いの複製を捨てる" in log and "語彙を漏らしている" in log


def test_generate_from_paths_variant_passes_bm25_when_alias_not_in_terminal(
        tmp_path: Path, capsys):
    """対照: 別表記が終端に出なければ複製は語彙漏れ検品を通る (検品が実際に走った上で)。"""
    chunks_dir = tmp_path / "chunks"
    _write_large_chunks(chunks_dir)
    output = generate_from_paths(
        [_paired_path("給水用揚水機")], chunks_dir, tmp_path / "out",
        model="generator", provenance_model="judge", kg_snapshot="s",
        llm=lambda **_: _generation_result(),
        compose_llm=lambda **_: _COMPOSE_OK,
        provenance_llm=lambda **_: {"entailed": True, "reason": "明記"},
    )
    log = capsys.readouterr().out
    assert "語彙漏れ検品を省略" not in log
    assert len(output.read_text(encoding="utf-8").splitlines()) == 2, log


# ---------- 除外系統の複製 (generate_from_exclusions, 2026-11-14) ----------

def _exclusion(alias: str, predicate: str = "EXCLUDES") -> KGPath:
    return KGPath(edges=[PathEdge(
        "ボイラーA", predicate, "検査B", ["doc1__c0000"], 2, ["ボイラーA"], ["検査B"],
        subject_aliases=[alias])])


def _write_exclusion_chunks(directory: Path) -> None:
    directory.mkdir()
    chunk = Chunk(chunk_id="doc1__c0000", doc_id="doc1",
                  text="ボイラーAについては、検査Bの規定を適用しない。")
    (directory / "fixture.jsonl").write_text(chunk.model_dump_json() + "\n", encoding="utf-8")


def _exclusion_result() -> dict:
    return {
        "question": "ボイラーAに検査Bの規定は適用されますか？",
        "answer": "ボイラーAには検査Bの規定は適用されません。",
        "rationale": [{"doc_id": "doc1", "chunk_id": "doc1__c0000", "page": None,
                       "text": "ボイラーAについては、検査Bの規定を適用しない。"}],
        "difficulty_rationale": "除外条項1片",
    }


def test_generate_from_exclusions_writes_term_variant_pair(tmp_path: Path, capsys):
    from rageval_rag.generate_kg import generate_from_exclusions
    chunks_dir = tmp_path / "chunks"
    _write_exclusion_chunks(chunks_dir)
    out = generate_from_exclusions(
        [_exclusion("Aボイラー")], chunks_dir, tmp_path / "out",
        model="gen", provenance_model="judge", kg_snapshot="s",
        llm=lambda **_: _exclusion_result(),
        compose_llm=lambda **_: {"valid": True, "relation": "ボイラーAは検査Bの規定から除外される"},
        provenance_llm=lambda **_: {"entailed": True, "reason": "明記"},
        max_items=1,
    )
    lines = out.read_text(encoding="utf-8").splitlines()
    log = capsys.readouterr().out
    assert len(lines) == 2, log
    base, variant = (QAItem.model_validate_json(x) for x in lines)
    assert base.kg_query_type == variant.kg_query_type == "negation_exhaustive"
    assert base.kg_path.shape == variant.kg_path.shape == "exclusion"
    assert variant.question.startswith("Aボイラーに")
    assert variant.kg_novelty == "unknown_term"
    assert variant.kg_path.term_substitution["base_qa_id"] == base.qa_id
    assert "wrote 1 QAs (+ 表記違いの複製 1)" in log


def test_generate_from_exclusions_max_items_counts_only_base_questions(tmp_path: Path, capsys):
    from rageval_rag.generate_kg import generate_from_exclusions
    chunks_dir = tmp_path / "chunks"
    _write_exclusion_chunks(chunks_dir)
    mats = [_exclusion("Aボイラー", p) for p in ("EXCLUDES", "DOES_NOT_APPLY_TO", "EXCLUDED_FROM")]
    out = generate_from_exclusions(
        mats, chunks_dir, tmp_path / "out",
        model="gen", provenance_model="judge", kg_snapshot="s",
        llm=lambda **_: _exclusion_result(),
        compose_llm=lambda **_: {"valid": True, "relation": "ボイラーAは検査Bの規定から除外される"},
        provenance_llm=lambda **_: {"entailed": True, "reason": "明記"},
        max_items=2,
    )
    lines = out.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 4, capsys.readouterr().out
