"""Streamlit dashboard for visualizing a QA JSONL dataset.

Design principles (避けたい問題に基づく):
- チャートタイトル/凡例の日本語は Vega で文字化けする → st.markdown で書く
- カテゴリ数が少ないとバーが太すぎてみづらい → 横向き(mark_bar)で固定行高にする
- 軸単位の混在(% vs count)はやめる → ぜんぶ件数+割合をテキスト表記
- 1画面詰め込みすぎ → タブ + 1タブ最大3チャート

Usage:
    streamlit run src/rageval_rag/stats_app.py -- --in data/raw
"""

from __future__ import annotations

import argparse
import glob
from pathlib import Path
from typing import Any

import altair as alt
import pandas as pd
import streamlit as st

from rageval_rag.aspects import (
    ALL_ASPECTS,
    ASPECT_DESCRIPTIONS,
    ASPECT_EXAMPLES,
    ASPECT_LABELS,
    ASPECT_TO_CATEGORY,
)
from rageval_rag.schema import QAItem

# 目標値・合格線・表示ラベルの正本は webapi/labels.py (合格線はさらにその先の
# filter.DEFAULT_* を引く)。以前はこの画面と配信側に同じ数値を二重に書いており、
# 目標を変えたとき片方だけ直すと Streamlit と Web が別の合格線で同じデータを
# 評価していた (監査 rank 36)。ここでは引くだけにする。
from rageval_rag.webapi.labels import (
    ANSWERABILITY_PASS,
    ASPECT_MIN_PER,
    GROUNDING_PASS,
    PILOT_SIZE_RANGE,
    TARGET_ABSTENTION,
    TARGET_ANSWER_DIFF,
    TARGET_SEARCH_DIFF,
    UNIQUENESS_PASS,
)
from rageval_rag.webapi.labels import CATEGORY_LABELS as CATEGORY_LABELS_JA
from rageval_rag.webapi.labels import CATEGORY_ORDER as _CATEGORY_ORDER
from rageval_rag.webapi.labels import DIFF_ORDER as _DIFF_ORDER
from rageval_rag.webapi.labels import DIFFICULTY_LABELS as DIFFICULTY_LABELS_JA
from rageval_rag.webapi.labels import (
    ALL_DIFFICULTY_MATCH,
    ALL_LEAKAGE,
    ALL_RAG_ANSWER_MATCH,
    DIFFICULTY_MATCH_LABELS,
    EVIDENCE_LABELS as EVIDENCE_STRICTNESS_LABELS,
    LEAKAGE_LABELS,
    RAG_ANSWER_MATCH_LABELS,
)
from rageval_rag.webapi.labels import CORPUS_LABELS
from rageval_rag.webapi.service import (
    REVIEWED_DIR_NAME,
    kg_derived_fields,
    legacy_review_mirror_path,
    review_mirror_path,
)
from rageval_rag.tracks.kg_poc import (
    ALL_KG_EVAL_BUCKETS,
    ALL_KG_RELATION_CATEGORIES,
    CERTIFICATION_STATE_LABELS,
    CERTIFICATION_STATES,
    KG_EVAL_BUCKET_LABELS,
    KG_RELATION_CATEGORY_LABELS,
)

# ---------------- Plan targets ----------------

# 並びは Literal 由来 (labels 経由)。カテゴリを増やしたときに絞り込みの初期値から
# 漏れて件数だけが静かに減る、という取りこぼしを防ぐため手書きにしない。
CATEGORY_ORDER = list(_CATEGORY_ORDER)
DIFF_ORDER = list(_DIFF_ORDER)


JP_FONT = "Yu Gothic UI, Meiryo, Hiragino Sans, sans-serif"

# ---------------- Color palettes ----------------

# 信号色: 易=緑, 中=黄, 難=赤
DIFFICULTY_COLORS = {"Easy": "#22c55e", "Medium": "#f59e0b", "Hard": "#ef4444"}
CATEGORY_COLORS = {
    "Integration": "#3b82f6",
    "Reasoning":   "#8b5cf6",
    "Logic":       "#06b6d4",
    "Figure":      "#f59e0b",
    "Abstention":  "#6b7280",
}
LEAKAGE_COLORS = {"pass": "#22c55e", "fail": "#ef4444"}
DIFFICULTY_MATCH_COLORS = {
    "aligned":  "#22c55e",
    "too_easy": "#3b82f6",
    "too_hard": "#ef4444",
}
REVIEW_STATUS_COLORS = {
    "pending":  "#9ca3af",
    "accepted": "#22c55e",
    "edited":   "#3b82f6",
    "rejected": "#ef4444",
}
EVIDENCE_STRICTNESS_COLORS = {
    "no-evidence": "#9ca3af",
    "hier-ref":    "#3b82f6",
    "coord-ref":   "#06b6d4",
    "multi-ref":   "#8b5cf6",
}
RAG_ANSWER_MATCH_COLORS = {
    "match":    "#22c55e",
    "partial":  "#f59e0b",
    "no_match": "#ef4444",
}
RAG_RETRIEVAL_HIT_COLORS = {
    "true":  "#22c55e",
    "false": "#ef4444",
}
# 色表に無い値の既定。値が増えたときに描画で落ちる/行が消えるのを避ける。
FALLBACK_COLOR = "#94a3b8"
# 関係の種類が札なしの問いを分布で数えるときの値 (表示は「札なし」)
NO_RELATION_CATEGORY = "__none__"

# ---------------- Display labels (内部値=英語、表示=日本語) ----------------

# この画面だけ「日本語 (英語)」の併記にする。日本語そのものは labels が正本で、
# 併記の形だけをここで作る (文言の二重管理を残さないため)。
CATEGORY_LABELS = {c: f"{CATEGORY_LABELS_JA.get(c, c)} ({c})" for c in CATEGORY_ORDER}
DIFFICULTY_LABELS = {d: f"{DIFFICULTY_LABELS_JA.get(d, d)} ({d})" for d in DIFF_ORDER}
RAG_RETRIEVAL_HIT_LABELS = {
    "true":  "命中",
    "false": "外れ",
}

# ---------------- IO ----------------

def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--in", dest="input", default="data/raw")
    parser.add_argument(
        "--track", default="general",
        choices=["all", "general", "kg_poc"],
        help="どの track の QA を表示するか",
    )
    parser.add_argument(
        "--data-root", dest="data_root", default=None,
        help="データ置き場 (dataset/chunks/reviewed をこの下から探す)。"
             "省略時は --in の親から推定する",
    )
    # Review-tab inputs (when 'レビュー' tab is used inside the dashboard)
    parser.add_argument("--reviewed-out", default="data/reviewed",
                        help="レビュー保存先ディレクトリ")
    parser.add_argument("--chunks", default="data/chunks",
                        help="チャンクディレクトリ (元チャンク表示用)")
    parser.add_argument("--reviewer", default="unknown")
    known, _ = parser.parse_known_args()
    return known


def _resolve_data_root(input_arg: str, explicit: str | None = None) -> Path:
    """データ置き場を決める。

    以前は `./data` があればそれを無条件に採用していたため、`--in` に別の置き場
    (外付けのコーパスや検証用の写し) を渡しても捨てられ、候補に無ければ先頭の
    データセットに差し替わって、**指定したのとは別のコーパスの集計が無言で
    表示されていた** (監査 rank 31)。--in の親を既定にして、置き場と対象を
    必ず連動させる。
    """
    if explicit:
        return Path(explicit)
    p = Path(input_arg)
    # dir/ でも dir/file.jsonl でも「データセットの親」を置き場と見なす
    dataset_dir = p.parent if p.suffix == ".jsonl" else p
    return dataset_dir.parent


def _target_text(targets: dict[str, float]) -> str:
    """目標配分の説明文を目標値そのものから組む (見出しの写し違いを無くす)。"""
    return " / ".join(
        f"{DIFFICULTY_LABELS_JA.get(k, k)} {v:.1%}".replace(".0%", "%")
        for k, v in targets.items()
    )


def _select_dataset(ds_names: list[str], wanted: str) -> str:
    """--in が指すデータセットを候補から選ぶ。無ければ先頭に落とさず落とす。"""
    if wanted not in ds_names:
        raise ValueError(
            f"指定されたデータセットが見つかりません: {wanted} "
            f"(候補: {', '.join(ds_names) or 'なし'})"
        )
    return wanted


def _resolve_inputs(pattern: str) -> list[Path]:
    p = Path(pattern)
    if p.is_dir():
        return sorted(p.glob("*.jsonl"))
    if p.is_file():
        return [p]
    return [Path(x) for x in sorted(glob.glob(pattern))]


def _file_stamps(paths: tuple[str, ...]) -> tuple[tuple[int, int], ...]:
    """各ファイルの (更新時刻ns, 大きさ)。無いファイルは (-1, -1)。cache の鍵に入れる。"""
    out = []
    for p in paths:
        try:
            st_ = Path(p).stat()
            out.append((st_.st_mtime_ns, st_.st_size))
        except OSError:
            out.append((-1, -1))
    return tuple(out)


def _load_items(
    paths: tuple[str, ...], track_filter: str = "all",
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Load QAs. Returns (items, skipped_per_file).

    track_filter:
      - "all"     : 全件
      - "general" : KG-PoC (kg_query_type付き) を除外
      - "kg_poc"  : KG-PoC のみ

    2026-11-14: cache の鍵にファイルの更新時刻と大きさを入れた。以前は paths と
    track_filter だけが鍵で、KG タブの案内どおり `rageval-rag certify` で書き換えても
    再実行では古い件数 (未適用のまま) が出続け、要求ごとに読み直す Web 版とずれた。
    """
    return _load_items_cached(paths, track_filter, _file_stamps(paths))


@st.cache_data(show_spinner=False)
def _load_items_cached(
    paths: tuple[str, ...], track_filter: str,
    stamps: tuple[tuple[int, int], ...],
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """_load_items の本体。stamps は鍵にだけ使う (中身は読まない)。

    名前を `_` で始めないこと (st.cache_data は `_` 始まりの引数を鍵から外す)。
    """
    items: list[dict[str, Any]] = []
    skipped: dict[str, int] = {}
    for p in paths:
        path = Path(p)
        if not path.exists():
            continue
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    qa = QAItem.model_validate_json(line)
                    is_kg = qa.kg_query_type is not None or qa.kg_novelty is not None
                    if track_filter == "general" and is_kg:
                        continue
                    if track_filter == "kg_poc" and not is_kg:
                        continue
                    row = qa.model_dump(mode="json")
                    # 集計区分・認定の状態・関係の種類は Web 版と同じ関数で出す (2026-11-13)
                    row.update(kg_derived_fields(qa))
                    row["__source"] = path.name
                    row["__source_path"] = str(path.resolve())
                    items.append(row)
                except Exception:
                    skipped[path.name] = skipped.get(path.name, 0) + 1
    return items, skipped


def _is_kg_candidate(item: dict, answerability_pass: float = ANSWERABILITY_PASS) -> bool:
    """KG候補 = 判定LLMが答えあり (または未判定) と認めた問いのうち、vector RAG が落としたもの。

    Web 版 types.ts の isKgCandidate と同じ条件にする。2026-11-13 まで、この画面は
    judge_ok を見ずに数えており、判定の失敗・回答生成の障害による no_match が
    KG候補に混ざって、同じデータで Web 版より件数が多く出ていた。judge_ok=False は
    「照合できなかった」であって「vector RAG が解けなかった」ではない。
    """
    rv = item.get("rag_verification") or None
    if not rv or rv.get("answer_match") != "no_match":
        return False
    if rv.get("judge_ok") is False:
        return False
    score = (item.get("filter_scores") or {}).get("answerability")
    return score is None or score >= answerability_pass


def _is_kg_row(r) -> bool:
    """データフレームの1行が KG-PoC の問いか (欠けが NaN でも None でも偽になる形で見る)。"""
    return isinstance(r.get("kg_query_type"), str) or isinstance(r.get("kg_novelty"), str)


def _cert_text(r) -> str:
    """認定の状態の表示名。KG でない行は「—」(対象外と出すと一般系統が紛れる)。"""
    if not _is_kg_row(r):
        return "—"
    s = r.get("certification_state")
    return CERTIFICATION_STATE_LABELS.get(s, s) if isinstance(s, str) else "—"


def _to_dataframe(items: list[dict]) -> pd.DataFrame:
    if not items:
        return pd.DataFrame()
    rows = []
    for it in items:
        fs = it.get("filter_scores") or {}
        gen = it.get("generation") or {}
        ss = it.get("source_structure") or {}
        expl = it.get("explainability") or {}
        rd = it.get("retrieval_difficulty") or {}
        rv = it.get("rag_verification") or None
        if rv:
            rag_answer_match = rv.get("answer_match")
            raw_hit = rv.get("retrieval_hit")
            rag_retrieval_hit = bool(raw_hit) if raw_hit is not None else None
            rag_top_k = rv.get("top_k")
            rag_model = rv.get("rag_model")
            rag_answer = rv.get("rag_answer")
        else:
            rag_answer_match = None
            rag_retrieval_hit = None
            rag_top_k = None
            rag_model = None
            rag_answer = None
        rows.append({
            "qa_id": it.get("qa_id"),
            "source": it.get("__source"),
            "source_path": it.get("__source_path"),
            "question": it.get("question"),
            "answer": it.get("answer"),
            "business_scenario": it.get("business_scenario"),
            "kg_query_type": it.get("kg_query_type"),
            "kg_novelty": it.get("kg_novelty"),
            # 派生欄 (_load_items が kg_derived_fields で載せる)。判定はここで組み直さない
            "kg_eval_bucket": it.get("kg_eval_bucket"),
            "certification_state": it.get("certification_state"),
            "certification_reason": it.get("certification_reason") or "",
            "primary_relation_category": it.get("primary_relation_category"),
            "corpus": it.get("corpus"),
            "llm_knowledge": it.get("llm_knowledge"),
            "category": ", ".join(it.get("category") or []),
            "category_primary": (it.get("category") or ["unknown"])[0],
            "aspect_list": it.get("aspect") or [],
            "aspect_primary": (it.get("aspect") or ["unknown"])[0],
            "retrieval_level": it.get("retrieval_level"),
            "answer_level": it.get("answer_level"),
            "difficulty_rationale": it.get("difficulty_rationale"),
            "evidence_strictness": expl.get("evidence_strictness"),
            "uses_tables_charts": bool(ss.get("tables_charts")),
            "vocabulary_mismatch": bool(rd.get("vocabulary_mismatch")),
            "doc_id": (it.get("rationale") or [{}])[0].get("doc_id"),
            "n_rationale": len(it.get("rationale") or []),
            "review_status": it.get("review_status"),
            "answerability": fs.get("answerability"),
            "grounding": fs.get("grounding"),
            "uniqueness": fs.get("uniqueness"),
            "leakage": fs.get("leakage"),
            "difficulty_match": fs.get("difficulty_match"),
            "model": gen.get("model"),
            "prompt_version": gen.get("prompt_version"),
            "rag_answer_match": rag_answer_match,
            "rag_retrieval_hit": rag_retrieval_hit,
            "rag_top_k": rag_top_k,
            "rag_model": rag_model,
            "rag_answer": rag_answer,
            "kg_candidate": _is_kg_candidate(it),
        })
    return pd.DataFrame(rows)


# ---------------- Chart primitives ----------------

def _row_bar(
    df: pd.DataFrame,
    column: str,
    order: list[str],
    *,
    targets: dict[str, float] | None = None,
    color_map: dict[str, str] | None = None,
    label_map: dict[str, str] | None = None,
    height_per_row: int = 44,
    show_legend: bool = False,
) -> alt.LayerChart:
    """Horizontal bar with count + percent label inside; optional target tick.

    color_map / label_map: keyed by ORIGINAL value (English). label_map controls
    the Japanese display string used on axis + legend.
    """
    total = len(df) or 1
    counts = df[column].value_counts(dropna=False)

    def disp(v: str) -> str:
        return (label_map or {}).get(v, v)

    rows = []
    for v in order:
        n = int(counts.get(v, 0))
        rows.append({
            "value": str(v),
            "display": disp(str(v)),
            "count": n,
            "ratio": n / total,
            "label": f"{n}件 ({n / total:.0%})",
        })
    d = pd.DataFrame(rows)
    display_order = [disp(str(v)) for v in order]

    x_axis = alt.Axis(
        format="%",
        title="割合",
        titleFont=JP_FONT,
        grid=False,
        values=[0, 0.2, 0.4, 0.6, 0.8, 1.0],
    )
    y_axis = alt.Axis(
        labelLimit=240,
        labelFont=JP_FONT,
        labelFontSize=12,
        labelOverlap=False,
        labelPadding=6,
    )

    # Use a band-scale step so each row is guaranteed `height_per_row` pixels.
    y_scale = alt.Scale(domain=display_order, paddingInner=0.35, paddingOuter=0.2)

    base = alt.Chart(d).encode(
        y=alt.Y("display:N", sort=display_order, title=None, axis=y_axis, scale=y_scale),
    )

    if color_map:
        domain_disp = [disp(str(v)) for v in order if str(v) in color_map]
        range_ = [color_map[v] for v in order if str(v) in color_map]
        for v in order:
            if str(v) not in color_map:
                domain_disp.append(disp(str(v)))
                range_.append(FALLBACK_COLOR)
        color_enc = alt.Color(
            "display:N",
            scale=alt.Scale(domain=domain_disp, range=range_),
            legend=alt.Legend(orient="top", title=None, labelFont=JP_FONT, labelFontSize=12) if show_legend else None,
        )
        bars = base.mark_bar(cornerRadiusEnd=4).encode(
            x=alt.X("ratio:Q", axis=x_axis, scale=alt.Scale(domain=[0, 1])),
            color=color_enc,
            tooltip=[alt.Tooltip("display:N", title="値"), "count:Q", alt.Tooltip("ratio:Q", format=".1%")],
        )
    else:
        bars = base.mark_bar(color="#3b82f6", cornerRadiusEnd=4).encode(
            x=alt.X("ratio:Q", axis=x_axis, scale=alt.Scale(domain=[0, 1])),
            tooltip=[alt.Tooltip("display:N", title="値"), "count:Q", alt.Tooltip("ratio:Q", format=".1%")],
        )

    labels = base.mark_text(
        align="left", baseline="middle", dx=6, color="#111", font=JP_FONT, fontSize=12,
    ).encode(
        x="ratio:Q",
        text="label:N",
        opacity=alt.condition("datum.count > 0", alt.value(1.0), alt.value(0.35)),
    )
    layers = [bars, labels]
    if targets:
        td = pd.DataFrame([{"display": disp(str(v)), "target": targets.get(v, 0.0)} for v in order])
        target_ticks = (
            alt.Chart(td)
            .mark_tick(color="crimson", thickness=3, size=height_per_row - 10)
            .encode(
                x="target:Q",
                y=alt.Y("display:N", sort=display_order, scale=y_scale),
                tooltip=[alt.Tooltip("target:Q", format=".0%", title="目標")],
            )
        )
        layers.append(target_ticks)

    # Use `step` instead of fixed height so each row gets `height_per_row` reliably.
    chart = alt.layer(*layers).properties(
        height=alt.Step(height_per_row),
    )
    return chart


def _coverage_heatmap(df: pd.DataFrame) -> alt.LayerChart:
    """カテゴリ × 検索難易度のヒートマップ。"""
    cats = CATEGORY_ORDER
    diffs = DIFF_ORDER
    cats_disp = [CATEGORY_LABELS.get(c, c) for c in cats]
    diffs_disp = [DIFFICULTY_LABELS.get(d, d) for d in diffs]
    grid = []
    for c in cats:
        for d in diffs:
            n = int(((df["category_primary"] == c) & (df["retrieval_level"] == d)).sum())
            grid.append({
                "category": CATEGORY_LABELS.get(c, c),
                "retrieval_level": DIFFICULTY_LABELS.get(d, d),
                "count": n,
            })
    g = pd.DataFrame(grid)
    max_count = max(1, int(g["count"].max()))
    rects = (
        alt.Chart(g)
        .mark_rect(stroke="white", strokeWidth=2)
        .encode(
            x=alt.X("retrieval_level:N", sort=diffs_disp,
                    title="検索難易度", axis=alt.Axis(labelFont=JP_FONT, titleFont=JP_FONT, labelAngle=0)),
            y=alt.Y("category:N", sort=cats_disp,
                    title="カテゴリ", axis=alt.Axis(labelFont=JP_FONT, titleFont=JP_FONT)),
            color=alt.condition(
                "datum.count == 0",
                alt.value("#fde2e2"),
                alt.Color("count:Q",
                          scale=alt.Scale(scheme="yelloworangered", domain=[0, max_count]),
                          legend=alt.Legend(title="件数", titleFont=JP_FONT, orient="right")),
            ),
            tooltip=["category", "retrieval_level", "count"],
        )
    )
    text = (
        alt.Chart(g)
        .mark_text(fontSize=18, font=JP_FONT, fontWeight="bold")
        .encode(
            x=alt.X("retrieval_level:N", sort=diffs_disp),
            y=alt.Y("category:N", sort=cats_disp),
            text="count:Q",
            color=alt.condition(
                f"datum.count > {max_count * 0.6}",
                alt.value("white"),
                alt.value("#111"),
            ),
        )
    )
    return (rects + text).properties(height=300)


def _aspect_coverage_chart(df: pd.DataFrame) -> alt.LayerChart:
    """25観点それぞれの件数。目標(各3問)を満たすかを赤線で示す。"""
    # 各QAの aspect_list を展開
    exploded = df.explode("aspect_list").dropna(subset=["aspect_list"])
    counts = exploded["aspect_list"].value_counts()
    rows = []
    for asp in ALL_ASPECTS:
        n = int(counts.get(asp, 0))
        cat = ASPECT_TO_CATEGORY.get(asp, "?")
        rows.append({
            "aspect": asp,
            "display": f"[{cat}] {ASPECT_LABELS.get(asp, asp)}",
            "count": n,
            "category": cat,
            "label": f"{n}",
        })
    d = pd.DataFrame(rows)
    # カテゴリ順に並べる
    cat_order = {c: i for i, c in enumerate(CATEGORY_ORDER)}
    d = d.sort_values(by=["category", "aspect"], key=lambda s: s.map(cat_order) if s.name == "category" else s)
    display_order = d["display"].tolist()

    y_axis = alt.Axis(labelLimit=320, labelFont=JP_FONT, labelFontSize=11,
                       labelOverlap=False, labelPadding=6)
    y_scale = alt.Scale(domain=display_order, paddingInner=0.3, paddingOuter=0.2)
    base = alt.Chart(d).encode(
        y=alt.Y("display:N", sort=display_order, title=None, axis=y_axis, scale=y_scale),
    )
    color_enc = alt.Color(
        "category:N",
        scale=alt.Scale(
            domain=CATEGORY_ORDER,
            range=[CATEGORY_COLORS.get(c, FALLBACK_COLOR) for c in CATEGORY_ORDER],
        ),
        legend=alt.Legend(orient="top", title=None, labelFont=JP_FONT),
    )
    max_count = max(int(d["count"].max()), ASPECT_MIN_PER + 1)
    bars = base.mark_bar(cornerRadiusEnd=4).encode(
        x=alt.X("count:Q", title="件数", axis=alt.Axis(titleFont=JP_FONT)),
        color=color_enc,
        tooltip=["aspect", "category", "count"],
    )
    labels = base.mark_text(align="left", baseline="middle", dx=4, font=JP_FONT, fontSize=11).encode(
        x="count:Q", text="label:N",
        opacity=alt.condition("datum.count > 0", alt.value(1.0), alt.value(0.35)),
    )
    threshold = (
        alt.Chart(pd.DataFrame({"t": [ASPECT_MIN_PER]}))
        .mark_rule(color="crimson", strokeDash=[6, 4], size=2)
        .encode(x="t:Q", tooltip=[alt.Tooltip("t:Q", title="目標下限")])
    )
    return alt.layer(bars, labels, threshold).properties(height=alt.Step(24)).resolve_scale(color="independent")


def _hist_threshold(df: pd.DataFrame, column: str, threshold: float) -> alt.LayerChart:
    data = df[[column]].dropna().copy()
    if data.empty:
        return alt.Chart(pd.DataFrame({column: [], "count": []})).mark_bar()
    data["pass"] = data[column] >= threshold
    hist = (
        alt.Chart(data)
        .mark_bar()
        .encode(
            x=alt.X(f"{column}:Q", bin=alt.Bin(maxbins=10), title=None),
            y=alt.Y("count():Q", title="件数", axis=alt.Axis(titleFont=JP_FONT)),
            color=alt.Color(
                "pass:N",
                scale=alt.Scale(domain=[True, False], range=["#22c55e", "#ef4444"]),
                legend=alt.Legend(
                    orient="top", title=None,
                    labelExpr="datum.label == 'true' ? '合格' : '不合格'",
                    labelFont=JP_FONT,
                ),
            ),
            tooltip=["count()", alt.Tooltip("pass:N", title="合格?")],
        )
    )
    line = (
        alt.Chart(pd.DataFrame({"threshold": [threshold]}))
        .mark_rule(color="#111", strokeDash=[6, 4], size=2)
        .encode(x="threshold:Q", tooltip=[alt.Tooltip("threshold:Q", title="閾値")])
    )
    return alt.layer(hist, line).properties(height=220)


# ---------------- Status verbalizer ----------------

def _status_lines(df: pd.DataFrame) -> list[tuple[str, str]]:
    n = len(df)
    out: list[tuple[str, str]] = []
    if n == 0:
        return [("warn", "QA が 0 件です。先に `rageval-rag generate` を回してください。")]

    lo, hi = PILOT_SIZE_RANGE
    if n < lo:
        out.append(("warn", f"件数 {n} 件 — パイロット目標 {lo}-{hi} に未達"))
    elif n <= hi:
        out.append(("ok", f"件数 {n} 件 — パイロット規模 {lo}-{hi} に到達"))
    else:
        out.append(("ok", f"件数 {n} 件 — パイロット規模超過(標準フェーズへ)"))

    abstention_n = int((df["category_primary"] == "Abstention").sum())
    ar = abstention_n / n
    lo_a, hi_a = TARGET_ABSTENTION
    if lo_a <= ar <= hi_a:
        out.append(("ok", f"Abstention {abstention_n}件 ({ar:.0%}) — 目標 {lo_a:.0%}-{hi_a:.0%} 内"))
    else:
        msg = "不足" if ar < lo_a else "過多"
        out.append(("warn", f"Abstention {abstention_n}件 ({ar:.0%}) — 目標 {lo_a:.0%}-{hi_a:.0%} に対し{msg}"))

    gaps = [
        f"{c}×{d}"
        for c in CATEGORY_ORDER for d in DIFF_ORDER
        if int(((df["category_primary"] == c) & (df["retrieval_level"] == d)).sum()) == 0
    ]
    if gaps:
        out.append(("warn", f"未カバーセル {len(gaps)}個: {', '.join(gaps[:6])}{' …' if len(gaps) > 6 else ''}"))
    else:
        out.append(("ok", "カテゴリ×検索難易度のセルは全埋め"))

    # 25観点カバレッジ
    aspect_counts = df.explode("aspect_list")["aspect_list"].value_counts() if not df.empty else pd.Series(dtype=int)
    uncovered = [a for a in ALL_ASPECTS if int(aspect_counts.get(a, 0)) < ASPECT_MIN_PER]
    if uncovered:
        out.append((
            "warn",
            f"25観点中 {len(uncovered)}個が目標(各{ASPECT_MIN_PER}問)に未達: "
            f"{', '.join(uncovered[:5])}{' …' if len(uncovered) > 5 else ''}",
        ))
    else:
        out.append(("ok", f"25観点すべて目標(各{ASPECT_MIN_PER}問)を達成"))

    if df["answerability"].notna().any():
        scored = int(df["answerability"].notna().sum())
        passed = int(((df["answerability"] >= ANSWERABILITY_PASS) & (df["leakage"] != "fail")).sum())
        rate = passed / scored if scored else 0
        out.append(("info", f"判定済 {scored}件中、しきい値クリア {passed}件 ({rate:.0%})"))
    return out


# ---------------- Tab body renderers (分析タブの折りたたみ節から再利用) ----------------

def _render_quality_tab(df: pd.DataFrame) -> None:
    if not df["answerability"].notna().any():
        st.info("filter_scores がまだありません。`rageval-rag filter` を実行してください。")
        return
    st.caption("赤点線=しきい値。右側に山があれば良好。")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(f"**答えやすさ (answerability)** しきい値 ≥ {ANSWERABILITY_PASS}")
        st.altair_chart(_hist_threshold(df, "answerability", ANSWERABILITY_PASS), width="stretch")
    with c2:
        st.markdown(f"**根拠妥当性 (grounding)** しきい値 ≥ {GROUNDING_PASS}")
        st.altair_chart(_hist_threshold(df, "grounding", GROUNDING_PASS), width="stretch")
    with c3:
        st.markdown(f"**独自性 (uniqueness)** しきい値 ≥ {UNIQUENESS_PASS:.2f}")
        st.altair_chart(_hist_threshold(df, "uniqueness", UNIQUENESS_PASS), width="stretch")

    st.markdown("#### 棄却理由内訳")
    # 棒の名前にも合格線を埋め込む。閾値を動かすと判定だけが追随して名前が旧値を
    # 表示し続けるので、判定と同じ定数から文字列を組む (監査 rank 47)。
    reasons: list[dict] = []
    for _, row in df.iterrows():
        if pd.notna(row["answerability"]) and row["answerability"] < ANSWERABILITY_PASS:
            reasons.append({"reason": f"answerability < {ANSWERABILITY_PASS:g}"})
        if row["leakage"] == "fail":
            reasons.append({"reason": "leakage = fail"})
        if pd.notna(row["grounding"]) and row["grounding"] < GROUNDING_PASS:
            reasons.append({"reason": f"grounding < {GROUNDING_PASS:g}"})
        if pd.notna(row["uniqueness"]) and row["uniqueness"] < UNIQUENESS_PASS:
            reasons.append({"reason": f"uniqueness < {UNIQUENESS_PASS:.2f} (重複疑い)"})
    if reasons:
        rdf = pd.DataFrame(reasons)
        reason_order = sorted(rdf["reason"].unique(), key=lambda r: -int((rdf["reason"] == r).sum()))
        st.altair_chart(_row_bar(rdf, "reason", reason_order), width="stretch")
    else:
        st.success("棄却対象なし。全件しきい値クリア。")

    st.markdown("#### リーク判定 / 難易度整合")
    lc1, lc2 = st.columns(2)
    with lc1:
        if df["leakage"].notna().any():
            st.altair_chart(
                _row_bar(df.dropna(subset=["leakage"]), "leakage", list(ALL_LEAKAGE),
                         color_map=LEAKAGE_COLORS, label_map=LEAKAGE_LABELS, show_legend=True),
                width="stretch",
            )
    with lc2:
        if df["difficulty_match"].notna().any():
            st.altair_chart(
                _row_bar(df.dropna(subset=["difficulty_match"]), "difficulty_match",
                         list(ALL_DIFFICULTY_MATCH),
                         color_map=DIFFICULTY_MATCH_COLORS, label_map=DIFFICULTY_MATCH_LABELS,
                         show_legend=True),
                width="stretch",
            )


def _render_list_tab(df: pd.DataFrame) -> None:
    st.caption(
        "カラムヘッダクリックでソート。レビュー状況はサイドバーで絞り込み・"
        "上部 KPI で件数確認。詳細は『個別表示』タブへ。"
    )
    is_kg_df = df["kg_query_type"].notna().any() if "kg_query_type" in df.columns else False

    def _diff(r) -> str:
        return f"{r['retrieval_level'] or '?'} / {r['answer_level'] or '?'}"

    def _score(r) -> str:
        a, g = r.get("answerability"), r.get("grounding")
        if pd.isna(a) and pd.isna(g):
            return "—"
        a_s = f"{a:.1f}" if pd.notna(a) else "—"
        g_s = f"{g:.1f}" if pd.notna(g) else "—"
        leak = r.get("leakage") or ""
        return f"{a_s}/{g_s}" + (" ⚠リーク" if leak == "fail" else "")

    def _tag(r) -> str:
        # KG の札は集計区分の表示名で出す (おとりを「否定・網羅」と見せない, 2026-11-13)
        bucket = r.get("kg_eval_bucket")
        if is_kg_df and isinstance(bucket, str):
            return KG_EVAL_BUCKET_LABELS.get(bucket, bucket)
        return r.get("category_primary") or ""

    rows = []
    for _, r in df.iterrows():
        row = {
            "質問": r.get("question") or "",
            "タグ": _tag(r),
            "難易度 (検索/回答)": _diff(r),
            "判定スコア (ans/grd)": _score(r),
        }
        if is_kg_df:
            row["認定"] = _cert_text(r)
            row["認定の理由"] = r.get("certification_reason") or ""
        rows.append(row)
    list_df = pd.DataFrame(rows)
    st.dataframe(
        list_df, width="stretch", hide_index=True, height=520,
        column_config={
            "質問": st.column_config.TextColumn(width="large"),
            "タグ": st.column_config.TextColumn(
                width="small",
                help="general track: カテゴリ / KG-PoC track: 集計区分 (おとり・グラフに無い参照は系統で出す)",
            ),
            "認定": st.column_config.TextColumn(
                width="small",
                help="認定の関門の結果。対象外 = 経路の記録が無い / 未適用 = まだ掛けていない",
            ),
            "認定の理由": st.column_config.TextColumn(width="medium"),
            "難易度 (検索/回答)": st.column_config.TextColumn(width="small"),
            "判定スコア (ans/grd)": st.column_config.TextColumn(
                width="small",
                help="answerability / grounding (各 5点満点)。⚠リークは judge が leakage=fail と判定",
            ),
        },
    )


def _render_detail_tab(df: pd.DataFrame, items: list[dict]) -> None:
    if len(df) == 0:
        st.info("対象がありません。")
        return
    ids = df["qa_id"].tolist()
    sel = st.selectbox("qa_id", ids, label_visibility="collapsed")
    row = df[df["qa_id"] == sel].iloc[0]
    is_kg = bool(row.get("kg_query_type"))

    # トップに識別子と分類タグを caption で一行
    diff_color = {"Easy": "green", "Medium": "orange", "Hard": "red"}
    parts: list[str] = [f"`{sel}`"]
    if is_kg:
        parts.append(f"track=`kg_poc` クエリ型=**{row['kg_query_type']}** 未知性=**{row['kg_novelty']}**")
        bucket = row.get("kg_eval_bucket")
        if isinstance(bucket, str):
            parts.append(f"区分=**{KG_EVAL_BUCKET_LABELS.get(bucket, bucket)}**")
        parts.append(f"認定=**{_cert_text(row)}**")
        rel = row.get("primary_relation_category")
        parts.append(
            f"関係の種類=**{KG_RELATION_CATEGORY_LABELS.get(rel, rel) if isinstance(rel, str) else '札なし'}**"
        )
        corpus = row.get("corpus")
        parts.append(
            f"コーパス=**{CORPUS_LABELS.get(corpus, corpus) if isinstance(corpus, str) else '未設定'}**"
        )
        if row.get("llm_knowledge"):
            parts.append(f"LLM既知性=**{row['llm_knowledge']}**")
    else:
        aspects_str = ", ".join(row["aspect_list"]) if isinstance(row["aspect_list"], list) else ""
        parts.append(f"カテゴリ=**{row.get('category_primary', '?')}** 観点=**{aspects_str}**")
    parts.append(f"検索=:{diff_color.get(row['retrieval_level'], 'gray')}[{row['retrieval_level']}]")
    parts.append(f"回答=:{diff_color.get(row['answer_level'], 'gray')}[{row['answer_level']}]")
    st.caption(" ・ ".join(parts))

    # Q/A をレビューパネルと同じスタイル
    col_qa, col_meta = st.columns([2, 1])
    with col_qa:
        st.markdown("**質問**")
        st.info(row["question"])
        st.markdown("**回答**")
        st.markdown("> " + (row["answer"] or "").replace("\n", "\n> "))
        if row.get("difficulty_rationale"):
            st.caption(f"難易度根拠: `{row['difficulty_rationale']}`")
    with col_meta:
        st.markdown("**判定スコア**")
        m1, m2 = st.columns(2)
        m1.metric("answerability", f"{row['answerability']:.1f}" if pd.notna(row['answerability']) else "—")
        m2.metric("grounding", f"{row['grounding']:.1f}" if pd.notna(row['grounding']) else "—")
        m3, m4 = st.columns(2)
        m3.metric("uniqueness", f"{row['uniqueness']:.2f}" if pd.notna(row['uniqueness']) else "—")
        m4.metric("leakage", str(row['leakage']) if pd.notna(row['leakage']) else "—")
        st.caption(f"source: `{row['source']}` ・ review: **{row['review_status']}**")
        if is_kg and row.get("certification_reason"):
            st.caption(f"認定の理由: {row['certification_reason']}")

    # rationale を本文として出す (chunk への参照)
    original = next((it for it in items if it.get("qa_id") == sel), None)
    if original and (rats := original.get("rationale") or []):
        st.markdown("**根拠** (生成時の引用)")
        for r in rats:
            st.markdown(f"- `{r.get('doc_id')}` (p.{r.get('page')}) — {r.get('text')}")

    if original:
        with st.expander("生 JSON"):
            st.json(original)


# ---------------- Main ----------------

def _render_usage_guide() -> None:
    """『使い方 — 3ステップ』。ヘッダーの popover から開く。"""
    st.markdown(
        "**使い方 — 3ステップ**\n\n"
        "1. **データセットを選ぶ** (左サイドバー上段)。"
        "`raw`=生成直後 / `filtered`=判定LLM通過 / `reviewed`=レビュー済み。"
        "ふだんは `filtered` を開いてレビューする。\n"
        "2. **「分析」タブで現在地を確かめる**。件数・難易度の配分・品質ゲート"
        "通過率が目標に届いているかを見る。\n"
        "3. **「レビュー」タブで1問ずつ判定する**。①質問と回答を読む → "
        "②根拠(黄色の箇所)を確かめる → ③採用/修正/却下。判定は即座に "
        "`reviewed/<データセット>/<元ファイル名>` に保存され、そのファイルが"
        "納品物になる。\n\n"
        "根拠の照合先チャンクは自動で探す。狙いを固定したいときはサイドバーの"
        "「詳細設定」から。"
    )


def _discover_data_sources(data_root: Path) -> tuple[list[tuple[str, list[str]]], list[str]]:
    """data_root 配下の (データセットdir, ファイル名) と chunks* dir を列挙する。

    reviewed/ はデータセットごとの入れ子 (reviewed/<データセット>/…) になったので、
    直下1段だけ潜って `reviewed/raw_kg_v1` のような名前でも候補に出す。潜らないと
    人手のレビュー結果がこの画面から見えなくなる (監査 rank 3 の保存先一本化に伴う)。
    """
    datasets: list[tuple[str, list[str]]] = []
    chunk_dirs: list[str] = []
    if not data_root.exists():
        return datasets, chunk_dirs
    for d in sorted(data_root.iterdir()):
        if not d.is_dir():
            continue
        jsonls = sorted(p.name for p in d.glob("*.jsonl"))
        if d.name.startswith("chunks"):
            if jsonls:
                chunk_dirs.append(d.name)
            continue
        if jsonls:
            datasets.append((d.name, jsonls))
        if d.name != REVIEWED_DIR_NAME:
            continue
        for sub in sorted(p for p in d.iterdir() if p.is_dir()):
            sub_jsonls = sorted(p.name for p in sub.glob("*.jsonl"))
            if sub_jsonls:
                datasets.append((f"{d.name}/{sub.name}", sub_jsonls))
    return datasets, chunk_dirs


def _auto_pick_chunks(
    items: list[dict], data_root: Path, chunk_dirs: list[str],
) -> str | None:
    """先頭数件の rationale が最も多く逐語一致する chunks* dir を選ぶ。"""
    import re as _re

    from rageval_rag.review_app import _resolve_anchor_chunks
    from rageval_rag.schema import QAItem

    sample = items[:8]
    best: str | None = None
    best_hits = -1
    for name in chunk_dirs:
        cdir = str(data_root / name)
        hits = 0
        for it in sample:
            try:
                qa = QAItem.model_validate(it)
            except Exception:
                continue
            anchors = _resolve_anchor_chunks(qa, cdir)
            stripped = _re.sub(r"\s+", "", "".join(c.text for c in anchors))
            for r in qa.rationale:
                needle = _re.sub(r"\s+", "", r.text)
                if needle and needle in stripped:
                    hits += 1
        if hits > best_hits:
            best, best_hits = name, hits
    return best


def _render_analysis_tab(df, items: list[dict], has_general: bool, has_kg: bool) -> None:
    """分析タブ: 健全性 + 分布 (常時) + カバレッジ/品質/RAG/KG (折りたたみ)。"""
    # --- 健全性チェック ---
    st.markdown("### 健全性チェック")
    st.caption("rag_eval_dataset_r1_plan の目標値に対する現在地。")
    for kind, msg in _status_lines(df):
        if kind == "ok":
            st.success(msg, icon=":material/check_circle:")
        elif kind == "warn":
            st.warning(msg, icon=":material/warning:")
        else:
            st.info(msg, icon=":material/info:")

    # --- 健全性スコアカード ---
    lo, hi = PILOT_SIZE_RANGE
    n_total = len(df)
    aspect_counts = (
        df.explode("aspect_list")["aspect_list"].value_counts()
        if not df.empty else pd.Series(dtype=int)
    )
    covered_aspects = int((aspect_counts >= 1).sum())
    well_covered = int((aspect_counts >= ASPECT_MIN_PER).sum())
    n_reviewed = int((df["review_status"].isin(["accepted", "edited", "rejected"])).sum())
    review_rate = n_reviewed / n_total if n_total else 0
    scored = df.dropna(subset=["answerability"])
    if len(scored):
        passed = int(((scored["answerability"] >= ANSWERABILITY_PASS) & (scored["leakage"] != "fail")).sum())
        quality_rate = passed / len(scored)
        quality_text = f"{quality_rate:.0%} ({passed}/{len(scored)})"
    else:
        quality_rate = None
        quality_text = "未判定"
    rag_verified = int(df["rag_answer_match"].notna().sum()) if "rag_answer_match" in df.columns else 0
    if rag_verified > 0:
        rag_match = int((df["rag_answer_match"] == "match").sum())
        rag_pass_rate = rag_match / rag_verified
        rag_pass_text = f"{rag_pass_rate:.0%} ({rag_match}/{rag_verified})"
    else:
        rag_pass_rate = None
        rag_pass_text = "—"

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric(
        f"件数 (目標 {lo}-{hi})", f"{n_total} 件",
        delta=f"{n_total - lo:+d} 対パイロット下限" if n_total else None,
        delta_color="normal" if n_total >= lo else "inverse",
    )
    k2.metric("観点カバレッジ (≥1問)", f"{covered_aspects} / 25",
              delta=f"目標達成(≥{ASPECT_MIN_PER}問): {well_covered}/25")
    k3.metric("レビュー進捗", f"{review_rate:.0%}", delta=f"{n_reviewed}/{n_total} 件")
    k4.metric("品質ゲート通過率", quality_text,
              delta=None if quality_rate is None else ("健全" if quality_rate >= 0.7 else "要改善"),
              delta_color="normal" if (quality_rate or 0) >= 0.7 else "inverse")
    k5.metric("RAG検証通過率", rag_pass_text,
              delta=None if rag_pass_rate is None else ("vector RAGで充足" if rag_pass_rate >= 0.7 else "KG候補多め"),
              delta_color="off" if rag_pass_rate is None else ("normal" if rag_pass_rate >= 0.7 else "inverse"),
              help="rag_verification 未実行時は '—'")

    st.divider()

    # --- 分布の俯瞰 ---
    st.markdown("### 分布の俯瞰")
    st.caption("赤縦線=目標値。バーが赤線に近いほど良い配分。")
    oc1, oc2, oc3 = st.columns(3)
    with oc1:
        st.markdown("**カテゴリ**")
        st.altair_chart(
            _row_bar(df, "category_primary", CATEGORY_ORDER,
                     color_map=CATEGORY_COLORS, label_map=CATEGORY_LABELS),
            width="stretch",
        )
    with oc2:
        st.markdown(f"**検索難易度** (目標: {_target_text(TARGET_SEARCH_DIFF)})")
        st.altair_chart(
            _row_bar(df, "retrieval_level", DIFF_ORDER, targets=TARGET_SEARCH_DIFF,
                     color_map=DIFFICULTY_COLORS, label_map=DIFFICULTY_LABELS),
            width="stretch",
        )
    with oc3:
        st.markdown(f"**回答難易度** (目標: {_target_text(TARGET_ANSWER_DIFF)})")
        st.altair_chart(
            _row_bar(df, "answer_level", DIFF_ORDER, targets=TARGET_ANSWER_DIFF,
                     color_map=DIFFICULTY_COLORS, label_map=DIFFICULTY_LABELS),
            width="stretch",
        )
    if has_general:
        # 見出しも帯の満杯基準も目標値から組む。片方だけ直値だと、警告文は新しい
        # 目標を語るのに帯と見出しは旧値のまま、という自己矛盾が同一画面に出る
        # (監査 rank 46)。
        lo_a, hi_a = TARGET_ABSTENTION
        st.markdown(f"**棄権 (Abstention) 比率** (目標: {lo_a:.0%}-{hi_a:.0%})")
        absten_n = int((df["category_primary"] == "Abstention").sum())
        absten_r = absten_n / len(df) if len(df) else 0
        st.progress(min(absten_r / hi_a, 1.0) if hi_a else 0.0,
                    text=f"{absten_n} 件 / {len(df)} 件 = {absten_r:.1%}")

    st.divider()

    # --- 折りたたみ節: カバレッジ / 品質 / RAG / KG (データが無い節は出さない) ---
    if has_general:
        n_gap = sum(
            1 for c in CATEGORY_ORDER for d in DIFF_ORDER
            if int(((df["category_primary"] == c) & (df["retrieval_level"] == d)).sum()) == 0
        )
        with st.expander(
            f"カバレッジ (25観点)　—　目標達成 {well_covered}/25 観点 ・ 未カバーセル {n_gap} 個",
            expanded=False,
        ):
            st.markdown("#### カテゴリ × 検索難易度")
            st.caption("赤背景セル = 0件 (Phase 2 の補充対象)")
            st.altair_chart(_coverage_heatmap(df), width="stretch")
            st.markdown(f"#### 25観点カバレッジ (目標: 各観点 最低 {ASPECT_MIN_PER}問)")
            st.caption("赤縦線が目標下限。バーが赤線より右なら達成。")
            st.altair_chart(_aspect_coverage_chart(df), width="stretch")
            st.markdown("#### ドキュメント別件数")
            doc_order = sorted(df["doc_id"].dropna().unique())
            st.altair_chart(_row_bar(df, "doc_id", doc_order), width="stretch")

            st.markdown(f"#### 25観点リファレンス (目標: 各観点 ≥ {ASPECT_MIN_PER} 問)")
            for cat in CATEGORY_ORDER:
                aspects_in_cat = [a for a in ALL_ASPECTS if ASPECT_TO_CATEGORY.get(a) == cat]
                n_achieved = sum(1 for a in aspects_in_cat if int(aspect_counts.get(a, 0)) >= ASPECT_MIN_PER)
                cat_label = CATEGORY_LABELS.get(cat, cat)
                with st.expander(f"**{cat_label}**  ({n_achieved} / {len(aspects_in_cat)} 観点が目標達成)",
                                 expanded=False):
                    rows = []
                    for a in aspects_in_cat:
                        cnt = int(aspect_counts.get(a, 0))
                        status = "✓" if cnt >= ASPECT_MIN_PER else ("△" if cnt > 0 else "✗")
                        rows.append({
                            "状態": status, "観点": ASPECT_LABELS.get(a, a), "件数": cnt,
                            "観点ID": a, "定義": ASPECT_DESCRIPTIONS.get(a, ""),
                            "現場例": ASPECT_EXAMPLES.get(a, ""),
                        })
                    st.dataframe(
                        pd.DataFrame(rows), width="stretch", hide_index=True,
                        column_config={
                            "状態": st.column_config.TextColumn(width="small"),
                            "件数": st.column_config.NumberColumn(width="small"),
                            "観点ID": st.column_config.TextColumn(width="small"),
                            "観点": st.column_config.TextColumn(width="medium"),
                            "定義": st.column_config.TextColumn(width="large"),
                            "現場例": st.column_config.TextColumn(width="large"),
                        },
                    )

    with st.expander(f"品質スコア (判定LLM)　—　ゲート通過 {quality_text}", expanded=False):
        _render_quality_tab(df)

    if rag_verified > 0:
        # KG候補は _is_kg_candidate 1本で数える (Web 版の見出しと同じ数字にする)
        cand = df[df["kg_candidate"]]
        n_cand = len(cand)
        n_cand_cert = int((cand["certification_state"] == "certified").sum())
        with st.expander(
            f"RAG検証 (実走)　—　検証済 {rag_verified} 件 ・ KG候補 (不一致・照合成立) {n_cand} 件"
            f" (うち{CERTIFICATION_STATE_LABELS['certified']} {n_cand_cert})",
            expanded=False,
        ):
            _render_rag_verify_tab(df)

    if has_kg:
        kg_mask = df["kg_query_type"].notna() | df["kg_novelty"].notna()
        kg_n = int(kg_mask.sum())
        n_cert = int((df.loc[kg_mask, "certification_state"] == "certified").sum())
        n_uncert = int((df.loc[kg_mask, "certification_state"] == "uncertified").sum())
        with st.expander(
            f"KG-PoC (3軸)　—　{kg_n} 件 ・ {CERTIFICATION_STATE_LABELS['certified']} {n_cert}"
            f" / {CERTIFICATION_STATE_LABELS['uncertified']} {n_uncert} 件",
            expanded=False,
        ):
            _render_kg_tab(df)


def main() -> None:
    args = _parse_args()
    st.set_page_config(page_title="rageval-rag", layout="wide", page_icon=":clipboard:")

    # ---- データ置き場と候補の探索 ----
    default_input = Path(args.input)
    data_root = _resolve_data_root(args.input, getattr(args, "data_root", None))
    datasets, chunk_dirs = _discover_data_sources(data_root)

    # ---- ヘッダー: タイトル + 使い方 ----
    h_title, h_help = st.columns([6, 1])
    with h_title:
        st.markdown("## rageval-rag — RAG評価データセットのレビューと分析")
    with h_help:
        with st.popover("❓ 使い方", use_container_width=True):
            _render_usage_guide()

    # ---- サイドバー ① データセット ----
    st.sidebar.markdown("**① データセットを選ぶ**")
    ds_names = [name for name, _ in datasets]
    ds_files = dict(datasets)
    # --in が「dir」でも「dir/file.jsonl」でも既定選択を合わせる
    if default_input.suffix == ".jsonl":
        default_ds_name, default_file = default_input.parent.name, default_input.name
    else:
        default_ds_name, default_file = default_input.name, None
    if ds_names:
        try:
            default_ds = _select_dataset(ds_names, default_ds_name)
        except ValueError as e:
            st.error(f"{e}　置き場は `{data_root}` です (--data-root で変えられます)")
            st.stop()
            return
        sel_ds = st.sidebar.selectbox(
            "データセット", ds_names, index=ds_names.index(default_ds),
            label_visibility="collapsed",
        )
        files = ds_files[sel_ds]
        sel_file = None
        if len(files) > 1:
            options = ["(全ファイル)"] + files
            file_idx = options.index(default_file) if default_file in options else 0
            picked = st.sidebar.selectbox(
                "ファイル", options, index=file_idx, label_visibility="collapsed")
            sel_file = None if picked == "(全ファイル)" else picked
        base = data_root / sel_ds
        pattern = str(base / sel_file) if sel_file else str(base)
    else:
        pattern = st.sidebar.text_input("path / dir / glob", args.input)
        sel_ds = pattern
    st.sidebar.caption("raw=生成直後 / filtered=判定通過 / reviewed=レビュー済み")

    # ---- サイドバー ② レビュー者 ----
    st.sidebar.markdown("**② レビュー者 (reviewed_by)**")
    reviewer = st.sidebar.text_input("reviewer", args.reviewer, label_visibility="collapsed")

    # ---- サイドバー 詳細設定 (トラック / チャンク) ----
    with st.sidebar.expander("詳細設定", expanded=False):
        track_options = {
            "自動 (全track)": "all",
            "general (25観点) のみ": "general",
            "KG-PoC (3軸) のみ": "kg_poc",
        }
        default_track = getattr(args, "track", "all")
        default_track_label = next((k for k, v in track_options.items() if v == default_track), "自動 (全track)")
        track_filter = track_options[st.selectbox(
            "トラックの表示", list(track_options),
            index=list(track_options).index(default_track_label),
        )]
        chunk_choices = ["自動 (一致する場所を探す)"] + chunk_dirs
        default_chunk = Path(args.chunks).name
        chunk_idx = chunk_choices.index(default_chunk) if default_chunk in chunk_choices else 0
        chunk_sel = st.selectbox("根拠の照合先チャンク", chunk_choices, index=chunk_idx)

    # ---- 読み込み ----
    paths = _resolve_inputs(pattern)
    if not paths:
        st.error(f"ファイルが見つかりません: {pattern}")
        return
    items, skipped = _load_items(tuple(str(p) for p in paths), track_filter=track_filter)
    df_all = _to_dataframe(items)
    if df_all.empty:
        st.warning("有効な QA がありません。データセットの選択を確認してください。")
        if skipped:
            st.caption(f"旧スキーマで {sum(skipped.values())} 件スキップ")
        return

    # ---- チャンク照合先の解決 (自動 or 明示) ----
    if chunk_sel.startswith("自動"):
        auto_key = f"_auto_chunks_{sel_ds}"
        if auto_key not in st.session_state:
            st.session_state[auto_key] = (
                _auto_pick_chunks(items, data_root, chunk_dirs)
                or (chunk_dirs[0] if chunk_dirs else "chunks")
            )
        chunks_name = st.session_state[auto_key]
        chunks_dir_resolved = str(data_root / chunks_name)
    else:
        chunks_name = chunk_sel
        chunks_dir_resolved = str(data_root / chunk_sel)

    # ---- サイドバー 絞り込み ----
    with st.sidebar.expander("絞り込み", expanded=False):
        cats_avail = sorted(df_all["category_primary"].dropna().unique())
        status_avail = sorted(df_all["review_status"].dropna().unique())
        src_avail = sorted(df_all["source"].dropna().unique())
        sel_cat = st.multiselect("カテゴリ", cats_avail, default=cats_avail)
        sel_status = st.multiselect("レビュー状況", status_avail, default=status_avail)
        sel_source = st.multiselect("ファイル", src_avail, default=src_avail)
    if skipped:
        st.sidebar.caption(f"旧スキーマ {sum(skipped.values())} 件をスキップ")

    df = df_all[
        df_all["category_primary"].isin(sel_cat)
        & df_all["review_status"].isin(sel_status)
        & df_all["source"].isin(sel_source)
    ]

    st.caption(
        f"{data_root}/{sel_ds} ・ 対象 {len(df)} / {len(df_all)} 件 ・ "
        f"照合先チャンク: {chunks_name}"
    )
    if df.empty:
        st.info("絞り込みで全件が除外されています。サイドバーの絞り込みを緩めてください。")
        return

    # ---- レビュー用 QAItem リスト (絞り込み後の source + qa_id) ----
    from rageval_rag.review_app import _save_review_item, render_review_panel
    from rageval_rag.schema import QAItem
    df_keys = set(zip(df["source_path"], df["qa_id"]))
    review_records = [
        (QAItem.model_validate(it), Path(str(it["__source_path"])))
        for it in items
        if (it.get("__source_path"), it.get("qa_id")) in df_keys
    ]
    review_state_key = (
        "review_qas", sel_ds, track_filter,
        tuple(sorted((str(source), str(qa_id)) for source, qa_id in df_keys)),
    )
    if st.session_state.get("_review_state_key") != review_state_key:
        st.session_state.review_qas = [qa for qa, _ in review_records]
        st.session_state.review_sources = {
            id(qa): str(source) for qa, source in review_records
        }
        st.session_state.rv_idx = 0
        st.session_state._review_state_key = review_state_key
    reviewed_dir = Path(args.reviewed_out)

    def _save_from_dashboard(qa: QAItem) -> None:
        # 保存先は webapi.service.review_mirror_path に一本化する。平たい
        # 「保存先/元ファイル名」だと data/raw_x/batch.jsonl と
        # data/filtered_x/batch.jsonl が同じ場所を奪い合い、片方を保存した瞬間に
        # もう片方の人手判定が無警告で消えていた (監査 rank 3)。
        # 土台は「入れ子のミラー → 平たい旧配置 → 元ファイル」の順。旧配置を
        # 見ないと、移行直後に1問保存した瞬間「その1問以外すべて未判定」の
        # ミラーが新規に作られ、以後そちらが優先されて過去の判定が消える。
        source = Path(st.session_state.review_sources[id(qa)])
        _save_review_item(
            qa, source,
            review_mirror_path(data_root, source, reviewed_dir=reviewed_dir),
            legacy_review_mirror_path(data_root, source, reviewed_dir=reviewed_dir),
        )

    has_general = bool((df["kg_query_type"].isna() & df["kg_novelty"].isna()).any())
    has_kg = bool(df["kg_query_type"].notna().any() or df["kg_novelty"].notna().any())

    # ---- 3タブ: レビュー (既定) / 一覧 / 分析 ----
    tab_review, tab_list, tab_analysis = st.tabs(["レビュー", "一覧", "分析"])

    with tab_review:
        render_review_panel(
            items=st.session_state.review_qas,
            # render_review_panel の既定保存は使わず、元ファイル別 callback で保存する。
            out_path=reviewed_dir,
            chunks_dir=chunks_dir_resolved,
            reviewer=reviewer,
            key_prefix="rv",
            show_header=True,
            input_label=f"reviewed → <b>{reviewed_dir}/&lt;データセット&gt;/&lt;元ファイル名&gt;</b>",
            track_label=f"[{track_filter}]",
            on_save=_save_from_dashboard,
        )

    with tab_list:
        _render_list_tab(df)
        st.divider()
        st.markdown("#### 個別表示")
        _render_detail_tab(df, items)

    with tab_analysis:
        _render_analysis_tab(df, items, has_general, has_kg)


def _render_rag_verify_tab(df: pd.DataFrame) -> None:
    """RAG検証タブ: vector RAG が trivial に解ける問いを識別して KG 候補を浮かび上がらせる。"""
    verified_count = int(df["rag_answer_match"].notna().sum()) if "rag_answer_match" in df.columns else 0
    if verified_count == 0:
        st.warning("このデータには rag_verification がありません。'rageval-rag rag-verify' を先に走らせてください。")
        return

    # --- 健全性 KPI ---
    n_match = int((df["rag_answer_match"] == "match").sum())
    n_partial = int((df["rag_answer_match"] == "partial").sum())
    n_no_match = int((df["rag_answer_match"] == "no_match").sum())
    n_cand = int(df["kg_candidate"].sum())
    n_cand_cert = int((df[df["kg_candidate"]]["certification_state"] == "certified").sum())

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("検証済QA", verified_count)
    k2.metric("一致 (vector RAGが正答)", n_match)
    k3.metric("部分一致", n_partial)
    k4.metric("KG候補 (不一致・照合成立)", n_cand, delta=f"不一致 {n_no_match}件のうち",
              delta_color="off")
    # 候補の条件は変えず、認定の状態で内訳を出すだけ (不認定は対照群として残す, 2026-11-13)
    k5.metric(f"KG候補のうち{CERTIFICATION_STATE_LABELS['certified']}", n_cand_cert)

    st.divider()

    # --- 一致判定の分布 ---
    st.markdown("#### 一致判定の分布")
    st.caption("緑=一致 / 黄=部分一致 / 赤=不一致。赤が多いほど vector RAG では拾えていない問い (KG候補)。")
    verified_df = df.dropna(subset=["rag_answer_match"])
    st.altair_chart(
        _row_bar(
            verified_df, "rag_answer_match",
            list(ALL_RAG_ANSWER_MATCH),
            color_map=RAG_ANSWER_MATCH_COLORS,
            label_map=RAG_ANSWER_MATCH_LABELS,
            show_legend=True,
        ),
        width="stretch",
    )

    # --- 検索命中の分布 ---
    st.markdown("#### 検索命中の分布")
    st.caption("rationale チャンクが top-k に1個でも含まれたか。外れが多いと検索段階で取りこぼしている。")
    hit_df = df.dropna(subset=["rag_retrieval_hit"]).copy()
    # bool を str に変換して _row_bar に渡す
    hit_df["rag_retrieval_hit_str"] = hit_df["rag_retrieval_hit"].map(
        lambda b: "true" if bool(b) else "false"
    )
    st.altair_chart(
        _row_bar(
            hit_df, "rag_retrieval_hit_str",
            ["true", "false"],
            color_map=RAG_RETRIEVAL_HIT_COLORS,
            label_map=RAG_RETRIEVAL_HIT_LABELS,
            show_legend=True,
        ),
        width="stretch",
    )

    # --- 観点別の判定割合 ---
    st.markdown("#### 観点別の判定割合")
    st.caption("不一致の割合が高い観点が上 (= ベクトル検索が苦手な観点)。色: 緑=一致 / 黄=部分一致 / 赤=不一致。棒の長さは観点ごとの母数に対する割合。")
    exploded = verified_df.explode("aspect_list").dropna(subset=["aspect_list"])
    if not exploded.empty:
        agg_rows = []
        for asp, sub in exploded.groupby("aspect_list"):
            total = len(sub)
            if total == 0:
                continue
            for verdict in ALL_RAG_ANSWER_MATCH:
                n = int((sub["rag_answer_match"] == verdict).sum())
                agg_rows.append({
                    "aspect": asp,
                    "display": ASPECT_LABELS.get(asp, asp),
                    "verdict": verdict,
                    "verdict_label": RAG_ANSWER_MATCH_LABELS[verdict],
                    "count": n,
                    "ratio": n / total,
                    "total": total,
                    "no_match_rate": int((sub["rag_answer_match"] == "no_match").sum()) / total,
                })
        if agg_rows:
            adf = pd.DataFrame(agg_rows)
            # 不一致率の高い観点を上に
            sort_df = adf.groupby("display")["no_match_rate"].max().sort_values(ascending=False)
            sort_order = sort_df.index.tolist()

            verdict_order = list(ALL_RAG_ANSWER_MATCH)
            verdict_label_order = [RAG_ANSWER_MATCH_LABELS[v] for v in verdict_order]
            verdict_color_range = [RAG_ANSWER_MATCH_COLORS[v] for v in verdict_order]

            chart = (
                alt.Chart(adf)
                .mark_bar()
                .encode(
                    x=alt.X("ratio:Q", title="割合",
                            stack="zero",
                            axis=alt.Axis(format="%", titleFont=JP_FONT)),
                    y=alt.Y("display:N", sort=sort_order, title=None,
                            axis=alt.Axis(labelFont=JP_FONT, labelLimit=240)),
                    color=alt.Color(
                        "verdict_label:N",
                        scale=alt.Scale(domain=verdict_label_order, range=verdict_color_range),
                        legend=alt.Legend(orient="top", title=None,
                                          labelFont=JP_FONT, labelFontSize=12),
                    ),
                    order=alt.Order("verdict:N", sort="ascending"),
                    tooltip=[
                        alt.Tooltip("display:N", title="観点"),
                        alt.Tooltip("verdict_label:N", title="判定"),
                        alt.Tooltip("count:Q", title="件数"),
                        alt.Tooltip("total:Q", title="観点母数"),
                        alt.Tooltip("ratio:Q", title="割合", format=".1%"),
                    ],
                )
                .properties(height=alt.Step(28))
            )
            st.altair_chart(chart, width="stretch")
        else:
            st.info("観点情報がありません。")
    else:
        st.info("観点情報がありません (KG-PoC track の可能性)。")

    st.divider()

    # --- KG-opportunity 候補リスト ---
    st.markdown("#### KG候補リスト (vector RAG が落とした問い)")
    st.caption(
        "judge が答えあり と認めた、または未判定で、vector RAG が落とした問い。"
        "判定そのものが失敗した行 (照合不能) は障害由来なので含めない"
    )
    # 条件は _is_kg_candidate 1か所 (Web 版の isKgCandidate と同じ)。合格線は
    # ANSWERABILITY_PASS を引く。増産すべき QA を人が選び出す一覧なので、ここだけ
    # 旧値のまま残ると何の警告も出ずに選定が古い線で走る (監査 rank 45)。
    cand = df[df["kg_candidate"]].copy()
    if cand.empty:
        st.success("KG候補に該当する問いはありません。vector RAG が十分にカバーしています。")
    else:
        def _cand_tag(r) -> str:
            lst = r["aspect_list"]
            if isinstance(lst, list) and lst:
                return ", ".join(ASPECT_LABELS.get(a, a) for a in lst)
            b = r.get("kg_eval_bucket")
            return KG_EVAL_BUCKET_LABELS.get(b, b) if isinstance(b, str) else ""

        cand["観点"] = cand.apply(_cand_tag, axis=1)
        cand["認定"] = cand.apply(_cert_text, axis=1)
        view = cand[[
            "qa_id", "観点", "question", "answer",
            "rag_answer", "rag_retrieval_hit", "answerability",
            "認定", "certification_reason",
        ]].rename(columns={
            "qa_id":             "QA-ID",
            "question":          "質問",
            "answer":            "正答",
            "rag_answer":        "RAG の回答",
            "rag_retrieval_hit": "検索命中",
            "answerability":     "答えやすさ",
            "certification_reason": "認定の理由",
        })
        st.dataframe(
            view, width="stretch", hide_index=True, height=420,
            column_config={
                "QA-ID": st.column_config.TextColumn(width="small"),
                "観点": st.column_config.TextColumn(width="medium", help="general: 観点 / KG-PoC: 集計区分"),
                "認定": st.column_config.TextColumn(width="small"),
                "認定の理由": st.column_config.TextColumn(width="medium"),
                "質問": st.column_config.TextColumn(width="large"),
                "正答": st.column_config.TextColumn(width="large"),
                "RAG の回答": st.column_config.TextColumn(
                    width="large",
                    help="vector RAG が返した回答",
                ),
                "検索命中": st.column_config.CheckboxColumn(
                    width="small",
                    help="根拠チャンクが top-k に含まれたか",
                ),
                "答えやすさ": st.column_config.NumberColumn(
                    width="small", format="%.1f",
                    help=f"judge が判定した答えやすさ "
                         f"({ANSWERABILITY_PASS:g}以上で 'judge は答えあり' と認定)",
                ),
            },
        )


def _render_kg_tab(df: pd.DataFrame) -> None:
    """KG-PoC dashboard: 集計区分 × 未知性の行列 + 認定 + 関係の種類 + LLM既知性。"""
    from rageval_rag.tracks.kg_poc import (
        ALL_KG_NOVELTY,
        KG_NOVELTY_LABELS,
        LLM_KNOWLEDGE_LABELS,
    )

    st.markdown("### KG-PoC 評価設計フレーム")
    st.caption("3軸タグ (集計区分 × 未知性 × LLM既知性) の配分と、認定の関門の結果")

    # 総数は Web 版の isKg と同じく「型か未知性のどちらかがある問い」で数える。
    # 行列には区分と未知性の両方がある問いだけが入る。
    kg_df = df[df["kg_query_type"].notna() | df["kg_novelty"].notna()]
    if kg_df.empty:
        st.warning("KG-PoC track の QA が見つかりません。`rageval-rag generate --track kg_poc` で生成してください。")
        return

    # KPIs
    n_total = len(kg_df)
    n_probed = int(kg_df["llm_knowledge"].notna().sum())
    n_unknown = int((kg_df["llm_knowledge"] == "unknown").sum())
    k1, k2, k3 = st.columns(3)
    k1.metric("KG-PoC 総数", n_total)
    k2.metric("プロービング済", f"{n_probed}/{n_total}")
    k3.metric("LLM未知 (RAG必須)", n_unknown)

    # 認定の状態 (派生欄 certification_state。certified だけを見ると未適用が
    # 全部「認定」に見えるので、状態の欄で数える, 2026-11-13)
    cert_counts = kg_df["certification_state"].value_counts()
    for col, s in zip(st.columns(len(CERTIFICATION_STATES)), CERTIFICATION_STATES):
        col.metric(CERTIFICATION_STATE_LABELS.get(s, s), int(cert_counts.get(s, 0)))
    st.caption(
        "認定 = 型別表の条件を実測で満たした (KG が要る) / 不認定 = 対照群として保持し、"
        "「KG が要る」の集計から外す / 未適用 = 認定の関門をまだ掛けていない / "
        "対象外 = 経路の記録 (kg_path) が無い"
    )

    if n_probed == 0:
        st.info("`rageval-rag probe --in <jsonl>` を実行すると、LLM既知性が判定されます。")
    n_pending = int(cert_counts.get("pending", 0))
    if n_pending:
        # 2026-11-14: --dry-run は件数を出すだけで書かないので、2段の手順として書く。
        # Web 版はレビューのミラーがあればそちらを読むので、その旨も添える
        # (Web 版 KgTab.tsx の案内と同じ文面)
        st.info(
            f"認定が未適用の問いが {n_pending} 件あります。"
            "`uv run rageval-rag certify --in <jsonl> --dry-run` で件数を確かめ、"
            "`--dry-run` を外して流し直すと、測り直さずに保存済みの実測だけで書き込まれます。"
            "Web 版はレビューのミラー (data/reviewed/<データセット>/<ファイル名>) があれば"
            "そちらを読むので、ミラーにも `--in` で掛けてください。"
        )

    st.markdown("#### 集計区分 × 未知性 マトリクス")
    st.caption(
        "行は集計区分。おとり・グラフに無い参照は型の札 (否定・網羅 / マルチホップ) を借りているが、"
        "確かめている力が型と違うので系統の行で数える。セル数 = QA件数。0件セルは薄い色で表示。"
    )

    rows = []
    for b in ALL_KG_EVAL_BUCKETS:
        for nov in ALL_KG_NOVELTY:
            in_cell = (kg_df["kg_eval_bucket"] == b) & (kg_df["kg_novelty"] == nov)
            rows.append({
                "query_type":      KG_EVAL_BUCKET_LABELS.get(b, b),
                "novelty":         KG_NOVELTY_LABELS[nov],
                "count":           int(in_cell.sum()),
                "count_unknown":   int((in_cell & (kg_df["llm_knowledge"] == "unknown")).sum()),
                "count_certified": int((in_cell & (kg_df["certification_state"] == "certified")).sum()),
            })
    mdf = pd.DataFrame(rows)
    bucket_sort = [KG_EVAL_BUCKET_LABELS.get(b, b) for b in ALL_KG_EVAL_BUCKETS]

    # Domain は 0 を起点にして、低件数でも色のグラデーションが見える
    max_count = max(1, int(mdf["count"].max()))
    rects = (
        alt.Chart(mdf)
        .mark_rect(stroke="white", strokeWidth=2)
        .encode(
            x=alt.X("novelty:N", sort=[KG_NOVELTY_LABELS[n] for n in ALL_KG_NOVELTY],
                    title="未知性", axis=alt.Axis(labelFont=JP_FONT, titleFont=JP_FONT)),
            y=alt.Y("query_type:N", sort=bucket_sort,
                    title="集計区分", axis=alt.Axis(labelFont=JP_FONT, titleFont=JP_FONT)),
            color=alt.condition(
                "datum.count == 0",
                alt.value("#F0F0F0"),  # 0件 = 薄いグレー
                alt.Color(
                    "count:Q",
                    scale=alt.Scale(
                        scheme="yelloworangered",
                        domain=[0, max_count],
                    ),
                    legend=alt.Legend(title="件数", titleFont=JP_FONT),
                ),
            ),
            tooltip=[
                alt.Tooltip("query_type:N", title="集計区分"),
                alt.Tooltip("novelty:N", title="未知性"),
                alt.Tooltip("count:Q", title="件数"),
                alt.Tooltip("count_unknown:Q", title="うちLLM未知"),
                alt.Tooltip("count_certified:Q", title="うち認定"),
            ],
        )
    )
    # 件数によって自動的に色のコントラスト確保。高件数=濃赤、低件数=黄色
    text = (
        alt.Chart(mdf)
        .mark_text(fontSize=16, font=JP_FONT, fontWeight="bold")
        .encode(
            x=alt.X("novelty:N", sort=[KG_NOVELTY_LABELS[n] for n in ALL_KG_NOVELTY]),
            y=alt.Y("query_type:N", sort=bucket_sort),
            text="count:Q",
            color=alt.condition(
                f"datum.count > {max_count * 0.6}",
                alt.value("white"),
                alt.value("#111"),
            ),
        )
    )
    st.altair_chart((rects + text).properties(height=36 * len(ALL_KG_EVAL_BUCKETS)), width="stretch")
    n_in_matrix = int(mdf["count"].sum())
    if n_in_matrix < len(kg_df):
        st.caption(f"区分か未知性の無い {len(kg_df) - n_in_matrix} 件は行列に入らない。")

    # 区分別の認定 (件数のある区分だけ)
    st.markdown("#### 区分別の認定")
    st.caption("不認定も捨てずに対照群として残す。")
    # 区分 (型も供給系統も) の無い KG 問いは表に入らない。行列と同じく件数を書き添え、
    # 表の合計が上のタイルと合わない理由を残す (2026-11-14)
    n_no_bucket = int((~kg_df["kg_eval_bucket"].isin(ALL_KG_EVAL_BUCKETS)).sum())
    if n_no_bucket:
        st.caption(f"区分の無い {n_no_bucket} 件 (型の札も供給系統も無い KG 問い) は表に入らない。")
    cert_rows = []
    for b in ALL_KG_EVAL_BUCKETS:
        sub = kg_df[kg_df["kg_eval_bucket"] == b]
        if sub.empty:
            continue
        counts = sub["certification_state"].value_counts()
        row = {"集計区分": KG_EVAL_BUCKET_LABELS.get(b, b), "件数": len(sub)}
        for s in CERTIFICATION_STATES:
            row[CERTIFICATION_STATE_LABELS.get(s, s)] = int(counts.get(s, 0))
        cert_rows.append(row)
    if cert_rows:
        st.dataframe(pd.DataFrame(cert_rows), width="stretch", hide_index=True)

    # 関係の種類 (主札)
    st.markdown("#### 関係の種類 (主札)")
    st.caption(
        "経路の辺の述語から引き、最も特定的な札を主札とする (明示の札があればそれを優先)。"
        "既存の知識グラフから作る問いは骨格を依存系の述語に限るので、分類・階層と同一・別名は"
        "仕組みのうえで0件になる (コーパスの性質ではない)。"
    )
    rel_df = kg_df.assign(
        rel_cat=kg_df["primary_relation_category"].apply(
            lambda v: v if isinstance(v, str) else NO_RELATION_CATEGORY
        )
    )
    rel_order = list(ALL_KG_RELATION_CATEGORIES) + [NO_RELATION_CATEGORY]
    st.altair_chart(
        _row_bar(
            rel_df, "rel_cat", rel_order,
            label_map={**KG_RELATION_CATEGORY_LABELS, NO_RELATION_CATEGORY: "札なし"},
            height_per_row=32,
        ),
        width="stretch",
    )

    # 不認定の一覧
    st.markdown("#### 不認定の一覧")
    uncert = kg_df[kg_df["certification_state"] == "uncertified"]
    if uncert.empty:
        st.success("不認定の問いはありません。")
    else:
        st.dataframe(
            pd.DataFrame({
                "QA-ID": uncert["qa_id"],
                "集計区分": uncert["kg_eval_bucket"].map(
                    lambda b: KG_EVAL_BUCKET_LABELS.get(b, b) if isinstance(b, str) else "—"
                ),
                "理由": uncert["certification_reason"],
            }),
            width="stretch", hide_index=True,
            column_config={"理由": st.column_config.TextColumn(width="large")},
        )

    # LLM-knowledge breakdown by axis
    if n_probed > 0:
        st.markdown("#### LLM既知性内訳 (プロービング結果)")
        st.caption("「未知」セルが多いほど、KG-RAG 検証用データとして価値が高い (RAG 無しで答えられないため)")

        order = ["unknown", "known"]
        knowledge_labels = {k: LLM_KNOWLEDGE_LABELS[k] for k in order}
        st.altair_chart(
            _row_bar(
                kg_df.dropna(subset=["llm_knowledge"]),
                "llm_knowledge",
                order,
                color_map={"unknown": "#ef4444", "known": "#94a3b8"},
                label_map=knowledge_labels,
                show_legend=True,
            ),
            width="stretch",
        )


if __name__ == "__main__":
    main()
