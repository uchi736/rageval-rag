"""Streamlit 画面 (review_app / stats_app) の回帰テスト。

レビュー結果を失わない保存、保存先の規約、表示ラベル・合格線の一本化を凍結する。
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import pytest

from rageval_rag.review_app import (
    _checklist_groups,
    _merge_reviewed_items,
    _resolve_review_paths,
    _save_review_item,
)
from rageval_rag.schema import (
    Explainability,
    GenerationInfo,
    QAItem,
    Rationale,
    ReasoningComplexity,
    RetrievalDifficulty,
    SourceStructure,
)


def _qa(qa_id: str, *, kg: bool = False) -> QAItem:
    return QAItem(
        qa_id=qa_id,
        question=f"{qa_id} question",
        answer=f"{qa_id} answer",
        rationale=[Rationale(doc_id="doc", text="根拠として十分な長さを持つテキストです。")],
        category=[] if kg else ["Reasoning"],
        aspect=[] if kg else ["quantitative_calc"],
        kg_query_type="multi_hop" if kg else None,
        kg_novelty="unknown_relation" if kg else None,
        reasoning_complexity=ReasoningComplexity(),
        retrieval_difficulty=RetrievalDifficulty(),
        source_structure=SourceStructure(),
        explainability=Explainability(evidence_strictness="hier-ref"),
        retrieval_level="Easy",
        answer_level="Easy",
        difficulty_rationale="test",
        generation=GenerationInfo(
            model="mock", prompt_version="test", generated_at=datetime.now(),
        ),
    )


def test_merge_reviewed_items_restores_rows_missing_from_old_partial_mirror():
    general = _qa("general")
    kg = _qa("kg", kg=True)
    reviewed_general = general.model_copy(deep=True)
    reviewed_general.review_status = "accepted"

    merged = _merge_reviewed_items([general, kg], [reviewed_general])

    assert [qa.qa_id for qa in merged] == ["general", "kg"]
    assert [qa.review_status for qa in merged] == ["accepted", "pending"]


def test_save_review_item_preserves_other_tracks_legacy_lines_and_prior_reviews(
    tmp_path: Path,
):
    source = tmp_path / "filtered" / "batch.jsonl"
    source.parent.mkdir()
    general = _qa("general")
    kg = _qa("kg", kg=True)
    legacy = {"qa_id": "legacy", "old_schema": True}
    source.write_text(
        general.model_dump_json()
        + "\n"
        + kg.model_dump_json()
        + "\n"
        + json.dumps(legacy, ensure_ascii=False)
        + "\n",
        encoding="utf-8",
    )
    source_before = source.read_bytes()

    mirror = tmp_path / "reviewed" / source.name
    mirror.parent.mkdir()
    reviewed_general = general.model_copy(deep=True)
    reviewed_general.review_status = "accepted"
    # Simulate a mirror written by the old track-filtered implementation.
    mirror.write_text(reviewed_general.model_dump_json() + "\n", encoding="utf-8")

    reviewed_kg = kg.model_copy(deep=True)
    reviewed_kg.review_status = "rejected"
    _save_review_item(reviewed_kg, source, mirror)

    lines = mirror.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 3
    assert QAItem.model_validate_json(lines[0]).review_status == "accepted"
    assert QAItem.model_validate_json(lines[1]).review_status == "rejected"
    assert json.loads(lines[2]) == legacy
    assert source.read_bytes() == source_before
    assert not list(mirror.parent.glob(f".{mirror.name}.*.tmp"))


def test_save_review_item_seeds_from_legacy_flat_mirror(tmp_path: Path):
    """回帰: 入れ子の保存先へ移った直後、土台を平たい旧配置から引くこと。

    旧配置を見ないと、1問保存した瞬間に「その1問以外すべて未判定」の
    ミラーが新規に作られ、以後そちらが優先されて過去の人手判定が消える。
    """
    source = tmp_path / "filtered_kg" / "batch.jsonl"
    source.parent.mkdir()
    general, kg = _qa("general"), _qa("kg", kg=True)
    source.write_text(
        general.model_dump_json() + "\n" + kg.model_dump_json() + "\n",
        encoding="utf-8",
    )

    # 旧配置 (data/reviewed/batch.jsonl) にだけ判定済みが残っている状態
    legacy_mirror = tmp_path / "reviewed" / source.name
    legacy_mirror.parent.mkdir()
    reviewed_general = general.model_copy(deep=True)
    reviewed_general.review_status = "accepted"
    legacy_mirror.write_text(
        reviewed_general.model_dump_json() + "\n" + kg.model_dump_json() + "\n",
        encoding="utf-8",
    )

    mirror = tmp_path / "reviewed" / "filtered_kg" / source.name
    mirror.parent.mkdir(parents=True)
    reviewed_kg = kg.model_copy(deep=True)
    reviewed_kg.review_status = "rejected"
    _save_review_item(reviewed_kg, source, mirror, legacy_mirror)

    lines = mirror.read_text(encoding="utf-8").splitlines()
    assert [QAItem.model_validate_json(l).review_status for l in lines] == [
        "accepted", "rejected",
    ]
    # 旧配置は読むだけ (書き戻さない)
    legacy_lines = legacy_mirror.read_text(encoding="utf-8").splitlines()
    assert QAItem.model_validate_json(legacy_lines[1]).review_status == "pending"


# ---------------- 保存先の規約 (rank 3) ----------------

def test_review_paths_do_not_collide_across_datasets(tmp_path: Path):
    """同名ファイルが保存先を奪い合わないこと。

    filter が入力名をそのまま出力名にするため raw_x/batch.jsonl と
    filtered_x/batch.jsonl は普通に併存する。平たい「保存先/入力ファイル名」だと
    片方を保存した瞬間にもう片方の人手判定が無警告で消えていた。
    """
    data = tmp_path / "data"
    out = data / "reviewed"
    raw, filtered = data / "raw_x" / "batch.jsonl", data / "filtered_x" / "batch.jsonl"
    for p in (raw, filtered):
        p.parent.mkdir(parents=True)
        p.write_text("", encoding="utf-8")

    raw_mirror, raw_legacy = _resolve_review_paths(raw, out)
    filtered_mirror, _ = _resolve_review_paths(filtered, out)

    assert raw_mirror != filtered_mirror
    assert raw_mirror == out / "raw_x" / "batch.jsonl"
    assert filtered_mirror == out / "filtered_x" / "batch.jsonl"
    # 平たい旧配置は読み込みの土台としてだけ返る (書き出しには使わない)
    assert raw_legacy == out / "batch.jsonl"


def test_review_paths_use_the_webapi_convention(tmp_path: Path):
    """Streamlit 版と Web 版が同じ場所を読み書きすること (規約の分裂を防ぐ)。"""
    from rageval_rag.webapi.service import review_mirror_path

    data = tmp_path / "data"
    src = data / "raw" / "batch.jsonl"
    src.parent.mkdir(parents=True)
    src.write_text("", encoding="utf-8")

    mirror, _ = _resolve_review_paths(src, data / "reviewed")
    assert mirror == review_mirror_path(data, src)


# ---------------- ラベル・チェックリストの一本化 (rank 37/38) ----------------

def test_checklist_is_shared_with_the_web_ui():
    """減点表の項目が Streamlit と Web で一致すること。

    誤結合 (別文書の同番号の同一視) を指摘する f_join が Web 側にしか無く、
    同じ QA でも見る画面で指摘できる観点が違っていた。
    """
    from rageval_rag.webapi.labels import CHECKLIST_GENERAL, CHECKLIST_KG

    for is_kg, expected in ((True, CHECKLIST_KG), (False, CHECKLIST_GENERAL)):
        groups = _checklist_groups(_qa("x", kg=is_kg))
        assert [g for g, _ in groups] == [g["group"] for g in expected]
        assert [
            [(k, label, desc) for k, label, desc in items] for _, items in groups
        ] == [
            [(it["key"], it["label"], it["desc"]) for it in g["items"]] for g in expected
        ]

    kg_keys = {k for _, items in _checklist_groups(_qa("x", kg=True)) for k, _, _ in items}
    assert "f_join" in kg_keys


def test_diagnostic_labels_come_from_the_shared_table():
    """診断3軸のラベル表を画面ごとに持ち直したら落ちる。"""
    from rageval_rag import review_app
    from rageval_rag.webapi import labels

    assert review_app._DIAG_LABELS is labels.DIAG_LABELS
    assert review_app._CATEGORY_LABELS is labels.CATEGORY_LABELS
    assert review_app._EVIDENCE_LABEL is labels.EVIDENCE_LABELS
    assert review_app._OUTPUT_TYPE_LABEL is labels.OUTPUT_TYPE_LABELS


# ---------------- 集計画面 (rank 31 / 45 / 46 / 47) ----------------

def test_stats_data_root_follows_the_given_input(tmp_path: Path, monkeypatch):
    """--in に渡した置き場を ./data があっても捨てないこと。

    以前は ./data が存在する限りそれを採用したので、別置き場を指定したつもりで
    data 配下の別コーパスの集計が無言で表示されていた。
    """
    from rageval_rag.stats_app import _resolve_data_root

    (tmp_path / "data" / "raw").mkdir(parents=True)
    monkeypatch.chdir(tmp_path)

    assert _resolve_data_root("外付け/raw") == Path("外付け")
    assert _resolve_data_root("外付け/raw/batch.jsonl") == Path("外付け")
    assert _resolve_data_root("data/raw") == Path("data")
    # 明示指定が最優先
    assert _resolve_data_root("data/raw", "別置き場") == Path("別置き場")


def test_stats_missing_dataset_is_an_error_not_a_silent_swap():
    """--in が候補に無いとき、先頭のデータセットへ差し替えないこと。"""
    from rageval_rag.stats_app import _select_dataset

    assert _select_dataset(["raw", "filtered"], "filtered") == "filtered"
    with pytest.raises(ValueError):
        _select_dataset(["raw", "filtered"], "raw_kg_v1")


def test_stats_discovers_nested_reviewed_datasets(tmp_path: Path):
    """入れ子になったレビュー結果が集計画面の候補から消えないこと。"""
    from rageval_rag.stats_app import _discover_data_sources

    root = tmp_path / "data"
    (root / "raw").mkdir(parents=True)
    (root / "raw" / "batch.jsonl").write_text("", encoding="utf-8")
    (root / "reviewed" / "raw").mkdir(parents=True)
    (root / "reviewed" / "raw" / "batch.jsonl").write_text("", encoding="utf-8")

    datasets, _ = _discover_data_sources(root)
    assert dict(datasets) == {"raw": ["batch.jsonl"], "reviewed/raw": ["batch.jsonl"]}


def test_stats_thresholds_and_targets_come_from_one_place():
    """合格線・目標値をこの画面が持ち直したら落ちる。"""
    from rageval_rag import stats_app
    from rageval_rag.webapi import labels

    assert stats_app.ANSWERABILITY_PASS == labels.ANSWERABILITY_PASS
    assert stats_app.GROUNDING_PASS == labels.GROUNDING_PASS
    assert stats_app.UNIQUENESS_PASS == labels.UNIQUENESS_PASS
    assert stats_app.TARGET_ABSTENTION == labels.TARGET_ABSTENTION
    assert list(stats_app.CATEGORY_ORDER) == list(labels.CATEGORY_ORDER)
    # 説明文も目標値から組む (見出しだけ旧値が残らないこと)
    assert stats_app._target_text({"Easy": 0.5, "Hard": 0.25}) == "易 50% / 難 25%"


# ---------------- KG-PoC の区分・認定 (設計書3章・4-2, 2026-11-13) ----------------

def _kg_qa_with_path(
    qa_id: str,
    *,
    query_type: str = "multi_hop",
    source: str = "kg_covered",
    reason: str = "",
    certified: bool = True,
    answer_match: str | None = None,
    judge_ok: bool = True,
    answerability: float | None = None,
) -> QAItem:
    from rageval_rag.schema import KGPathEdgeProvenance, KGPathProvenance, RAGVerification

    qa = _qa(qa_id, kg=True)
    qa.kg_query_type = query_type  # type: ignore[assignment]
    qa.kg_path = KGPathProvenance(
        snapshot_id="s", path_text="A -> B",
        edges=[KGPathEdgeProvenance(subject="A", predicate="CAUSES", object="B",
                                    source_chunk_id="doc__c0", verification_reason="ok")],
        verifier_model="j", verified_at=datetime.now(),
        source=source,  # type: ignore[arg-type]
        certified=certified, certification_reason=reason,
    )
    if answer_match is not None:
        qa.rag_verification = RAGVerification(
            top_k=10, retrieved_chunk_ids=[], rag_answer="x",
            answer_match=answer_match,  # type: ignore[arg-type]
            judge_ok=judge_ok, rag_model="m", judge_model="j", verified_at=datetime.now(),
        )
    qa.filter_scores.answerability = answerability
    return qa


def _stats_row(qa: QAItem) -> dict:
    """stats_app._load_items と同じ形の1行 (model_dump + 派生欄)。"""
    from rageval_rag.webapi.service import kg_derived_fields

    row = qa.model_dump(mode="json")
    row.update(kg_derived_fields(qa))
    row["__source"] = "x.jsonl"
    return row


def test_stats_kg_candidate_matches_webui_rule():
    """KG候補の条件は Web 版 isKgCandidate と同じ: no_match かつ judge_ok≠False かつ
    答えやすさが未判定か合格線以上。照合不能 (judge_ok=False) を数えないこと。"""
    from rageval_rag.stats_app import ANSWERABILITY_PASS, _is_kg_candidate

    def cand(**kw) -> bool:
        return _is_kg_candidate(_kg_qa_with_path("q", **kw).model_dump(mode="json"))

    assert cand(answer_match="no_match") is True                       # 未判定は候補
    assert cand(answer_match="no_match", answerability=ANSWERABILITY_PASS) is True
    assert cand(answer_match="no_match", answerability=ANSWERABILITY_PASS - 0.5) is False
    assert cand(answer_match="no_match", judge_ok=False) is False     # 照合不能は外す
    assert cand(answer_match="partial") is False
    assert cand(answer_match="match") is False
    assert cand() is False                                             # 実測なし
    # 合格線は引数で差し替えられる (既定は labels の正本)
    qa = _kg_qa_with_path("q", answer_match="no_match", answerability=3.0).model_dump(mode="json")
    assert _is_kg_candidate(qa, answerability_pass=2.0) is True
    assert _is_kg_candidate(qa, answerability_pass=4.0) is False


def test_stats_dataframe_carries_kg_derived_columns():
    from rageval_rag.stats_app import _to_dataframe

    rows = [
        _stats_row(_kg_qa_with_path("cert", reason="理由あり", answer_match="no_match")),
        _stats_row(_kg_qa_with_path("ng", answer_match="no_match", judge_ok=False)),
        _stats_row(_kg_qa_with_path("decoy", query_type="negation_exhaustive",
                                    source="kg_decoy", reason="おとりは常に認定")),
        _stats_row(_qa("general")),
    ]
    df = _to_dataframe(rows).set_index("qa_id")
    for col in ("kg_eval_bucket", "certification_state", "certification_reason",
                "primary_relation_category", "corpus", "kg_candidate"):
        assert col in df.columns
    assert df.loc["cert", "certification_state"] == "certified"
    assert df.loc["cert", "certification_reason"] == "理由あり"
    assert df.loc["cert", "primary_relation_category"] == "causal"
    assert bool(df.loc["cert", "kg_candidate"]) is True
    assert bool(df.loc["ng", "kg_candidate"]) is False      # 照合不能
    assert df.loc["ng", "certification_state"] == "pending"
    # おとりは否定・網羅を名乗るが集計区分は系統
    assert df.loc["decoy", "kg_query_type"] == "negation_exhaustive"
    assert df.loc["decoy", "kg_eval_bucket"] == "kg_decoy"
    assert df.loc["general", "certification_state"] == "not_applicable"


def test_review_chips_show_bucket_and_certification():
    """おとりを「否定・網羅」と見せず、未適用を「認定」と見せないこと。"""
    from rageval_rag.review_app import _kg_chips

    decoy = _kg_chips(_kg_qa_with_path(
        "d", query_type="negation_exhaustive", source="kg_decoy", reason="常に認定",
    ))
    assert decoy["区分"].startswith("おとり (棄権が正解)")
    assert "否定・網羅" in decoy["区分"]   # 借りている札は括弧で添える
    assert decoy["認定"] == "認定"

    pending = _kg_chips(_kg_qa_with_path("p"))  # certified=True の既定だが理由が空
    assert pending["区分"] == "マルチホップ"
    assert pending["認定"] == "未適用"

    uncert = _kg_chips(_kg_qa_with_path("u", query_type="aggregation", certified=False,
                                        reason="被覆率 100%"))
    assert uncert["認定"] == "不認定"

    no_path = _kg_chips(_qa("n", kg=True))
    assert no_path["認定"] == "対象外"


def test_review_definition_uses_source_description_for_decoy_and_missing():
    from rageval_rag.review_app import _kg_definition_lines
    from rageval_rag.tracks.kg_poc import KG_QUERY_TYPE_DESCRIPTIONS
    from rageval_rag.webapi.labels import KG_EVAL_BUCKET_DESCRIPTIONS

    for source, borrowed in (("kg_decoy", "negation_exhaustive"), ("kg_missing", "multi_hop")):
        lines = _kg_definition_lines(_kg_qa_with_path("x", query_type=borrowed, source=source,
                                                      reason="常に認定"))
        text = "\n".join(lines)
        assert KG_EVAL_BUCKET_DESCRIPTIONS[source] in text
        assert KG_QUERY_TYPE_DESCRIPTIONS[borrowed] not in text
        assert "**認定**: 認定 — 常に認定" in text

    # 普通の型は型の定義文。未適用は理由が空であることを書く
    lines = "\n".join(_kg_definition_lines(_kg_qa_with_path("m")))
    assert KG_QUERY_TYPE_DESCRIPTIONS["multi_hop"] in lines
    assert "未適用" in lines
    assert "因果・依存" in lines
    assert "**コーパス**: 未設定" in lines


# ---------------- 画面の集計 (2026-11-14: テストの穴を埋める) ----------------

def _write_rows(path: Path, qas: list[QAItem]) -> None:
    path.write_text("".join(q.model_dump_json() + "\n" for q in qas), encoding="utf-8")


def test_stats_load_items_rereads_after_certify(tmp_path: Path):
    """回帰 (2026-11-14): _load_items の cache が path だけを鍵にしていて、案内どおり
    `rageval-rag certify` で書き換えても再実行で「未適用」のまま残った。"""
    import os

    from rageval_rag import stats_app
    from rageval_rag.rag_verify import certify_file
    from tests.test_rag_verify import _kg_qa_for_certify

    src = tmp_path / "kg.jsonl"
    qa = _kg_qa_for_certify(retrieved=("s__c0001",))
    _write_rows(src, [qa])
    items, _ = stats_app._load_items((str(src),), "all")
    assert [it["certification_state"] for it in items] == ["pending"]

    certify_file(src)
    st_ = src.stat()
    os.utime(src, ns=(st_.st_atime_ns, st_.st_mtime_ns + 1_000_000_000))  # 時刻の粒度に依らない
    items, _ = stats_app._load_items((str(src),), "all")
    assert [it["certification_state"] for it in items] == ["certified"]


def _render_kg_script(path: str) -> None:
    """AppTest 用: _load_items → _to_dataframe → _render_kg_tab を描画する。"""
    from rageval_rag import stats_app
    items, _ = stats_app._load_items((path,), "all")
    stats_app._render_kg_tab(stats_app._to_dataframe(items))


def _render_rag_script(path: str) -> None:
    from rageval_rag import stats_app
    items, _ = stats_app._load_items((path,), "all")
    stats_app._render_rag_verify_tab(stats_app._to_dataframe(items))


def _kg_screen_rows() -> list[QAItem]:
    """KG タブの集計を確かめる素材: 区分ごとの認定状態 + おとり + 区分の無い KG 問い + 一般系統。"""
    rows = [
        _kg_qa_with_path("m_cert", reason="終端不達", answer_match="no_match"),
        _kg_qa_with_path("m_pend", answer_match="no_match"),
        _kg_qa_with_path("agg_ng", query_type="aggregation", certified=False,
                         reason="被覆率 100%", answer_match="no_match"),
        _kg_qa_with_path("decoy", query_type="negation_exhaustive", source="kg_decoy",
                         reason="常に認定"),
    ]
    no_bucket = _qa("nobucket", kg=True)          # kg_novelty だけ・型も経路も無い
    no_bucket.kg_query_type = None
    rows.append(no_bucket)
    gen = _qa("general")
    gen.rag_verification = rows[0].rag_verification.model_copy()   # 一般系統の不一致候補
    rows.append(gen)
    return rows


def test_stats_kg_tab_renders_and_counts_add_up(tmp_path: Path):
    """KG タブを実際に描画し、タイル・区分別の表・注記の件数が KG 総数と合うこと。

    おとりは否定・網羅でなく系統の行で数える (設計書3章)。区分の無い問いは表から落ちるが、
    その件数を書き添える。
    """
    from streamlit.testing.v1 import AppTest

    src = tmp_path / "kg.jsonl"
    _write_rows(src, _kg_screen_rows())
    at = AppTest.from_function(_render_kg_script, args=(str(src),), default_timeout=30)
    at.run()
    assert not at.exception, at.exception

    metrics = {m.label: m.value for m in at.metric}
    assert metrics["KG-PoC 総数"] == "5"                     # 一般系統は入らない
    assert (metrics["認定"], metrics["不認定"], metrics["未適用"], metrics["対象外"]) == (
        "2", "1", "1", "1")

    table = next(df.value for df in at.dataframe if "集計区分" in df.value.columns)
    by_bucket = table.set_index("集計区分")
    from rageval_rag.tracks.kg_poc import KG_EVAL_BUCKET_LABELS, KG_QUERY_TYPE_LABELS
    assert by_bucket.loc[KG_EVAL_BUCKET_LABELS["kg_decoy"], "件数"] == 1
    assert KG_QUERY_TYPE_LABELS["negation_exhaustive"] not in by_bucket.index
    assert by_bucket.loc[KG_QUERY_TYPE_LABELS["multi_hop"], "未適用"] == 1
    # 表の合計 + 区分の無い件数 = KG 総数
    assert int(table["件数"].sum()) + 1 == 5
    captions = " ".join(c.value for c in at.caption)
    assert "区分の無い 1 件" in captions
    infos = " ".join(i.value for i in at.info)
    assert "--dry-run` を外して" in infos and "ミラー" in infos


def test_stats_rag_verify_tab_renders(tmp_path: Path):
    """RAG検証タブが一般系統の候補を含むデータでも描画でき、KG候補のうち認定が数えられること。"""
    from streamlit.testing.v1 import AppTest

    src = tmp_path / "kg.jsonl"
    _write_rows(src, _kg_screen_rows())
    at = AppTest.from_function(_render_rag_script, args=(str(src),), default_timeout=30)
    at.run()
    assert not at.exception, at.exception
    metrics = {m.label: m.value for m in at.metric}
    cert_label = next(k for k in metrics if k.startswith("KG候補のうち"))
    assert metrics[cert_label] == "1"