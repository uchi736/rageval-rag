"""Web UI 用データ層。

Streamlit 版 review_app.py と同じ規約で動く:
- 読み込みは data/ 配下のディレクトリ・ファイル・glob
- レビュー保存は data/reviewed/<データセット>/<元ファイル名> へのミラー書き出し。
  保存先の決定は review_mirror_path が1箇所で行い、Streamlit 版もこれを呼ぶ
- 平たい旧配置 data/reviewed/<元ファイル名> は**読み込みのみ**後方互換で見る
  (既存のレビュー結果を失わないため)
- 根拠照合は「空白を無視した逐語一致」(filter.py / review_app.py と同じ規則)
"""

from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

from rageval_rag.chunker import load_chunks
from rageval_rag.evidence import find_spans, match_rationales, matched_chunks
from rageval_rag.schema import Chunk, QAItem
from rageval_rag.tracks.kg_poc import (
    certification_state,
    kg_eval_bucket,
    primary_relation_category,
    relation_categories,
)

REVIEWED_DIR_NAME = "reviewed"

_CHUNK_SUFFIX_RE = re.compile(r"__c\d+$")
_WS_RE = re.compile(r"\s+")


class ServiceError(Exception):
    """API がそのまま 4xx にして返す業務エラー。"""


def _norm(s: str) -> str:
    return _WS_RE.sub("", s)


# ---------------- パス解決 ----------------

def _is_within(path: Path, root: Path) -> bool:
    """path が root の中にあるか。

    文字列の接頭辞比較 (str.startswith) だと、data に対して data_backup のような
    **兄弟ディレクトリが通ってしまう** (実測済み)。パス要素単位で判定する。
    """
    try:
        return path.resolve().is_relative_to(root.resolve())
    except (OSError, ValueError):
        return False


def resolve_paths(data_root: Path, rel: str) -> list[Path]:
    """data_root 配下の相対パス (dir / file / glob) を JSONL ファイル列に解決する。

    data_root の外を指すパスは拒否する。
    """
    rel = (rel or "").strip().replace("\\", "/")
    if not rel:
        raise ServiceError("path が空です")
    root = data_root.resolve()
    if "*" in rel or "?" in rel:
        matches = sorted(root.glob(rel))
        files = [p for p in matches if p.is_file() and p.suffix == ".jsonl"]
    else:
        p = (root / rel).resolve()
        if not _is_within(p, root):
            raise ServiceError(f"data ディレクトリの外は参照できません: {rel}")
        if p.is_dir():
            files = sorted(p.glob("*.jsonl"))
        elif p.is_file():
            files = [p]
        else:
            files = []
    files = [f for f in files if _is_within(f.resolve(), root)]
    if not files:
        raise ServiceError(f"JSONL が見つかりません: {rel}")
    return files


def list_sources(data_root: Path) -> dict[str, Any]:
    """データセット候補 (JSONL を含むディレクトリ) とチャンクディレクトリの一覧。

    reviewed/ は `reviewed/<データセット>/…` の入れ子なので、直下1段だけ潜って
    `reviewed/raw_kg_v1` の形でも候補に出す (潜らないと人手のレビュー結果が
    一覧から消える)。
    """
    root = data_root.resolve()
    datasets: list[dict[str, Any]] = []
    chunk_dirs: list[str] = []
    if not root.exists():
        return {"datasets": [], "chunk_dirs": []}
    for d in sorted(root.iterdir()):
        if not d.is_dir():
            continue
        jsonls = sorted(d.glob("*.jsonl"))
        if d.name.startswith("chunks"):
            if jsonls:
                chunk_dirs.append(d.name)
            continue
        if jsonls:
            datasets.append({
                "name": d.name,
                "files": [f.name for f in jsonls],
            })
        if d.name != REVIEWED_DIR_NAME:
            continue
        for sub in sorted(p for p in d.iterdir() if p.is_dir()):
            sub_jsonls = sorted(sub.glob("*.jsonl"))
            if sub_jsonls:
                datasets.append({
                    "name": f"{d.name}/{sub.name}",
                    "files": [f.name for f in sub_jsonls],
                })
    return {"datasets": datasets, "chunk_dirs": chunk_dirs}


# ---------------- 読み込み ----------------

def _is_kg(item: dict[str, Any]) -> bool:
    return item.get("kg_query_type") is not None or item.get("kg_novelty") is not None


def kg_derived_fields(qa: QAItem) -> dict[str, Any]:
    """KG-PoC の派生欄 (設計書3章・4-2・5章, 2026-11-13)。

    判定の正本は tracks/kg_poc.py の関数で、ここはその結果を項目に載せるだけ。
    Web 版 (load_items / save_review) と Streamlit 版 (stats_app._load_items) が
    同じ欄を同じ関数で出す。画面側 (TypeScript) で同じ論理を書き直さないため。

    - kg_eval_bucket: 集計区分 (おとり・グラフに無い参照は型より系統が優先)
    - certification_state: 対象外 / 未適用 / 認定 / 不認定。certified だけを見ると
      未適用 (既定 True) が全部「認定」に見えるので、状態は必ずこの欄で読む
    - certification_reason: 認定ゲートの理由 (kg_path が無ければ空文字)
    - relation_categories / primary_relation_category: 経路の辺から引く関係の種類
    - corpus: 出題元のコーパス (未設定は None)
    """
    kp = qa.kg_path
    return {
        "kg_eval_bucket": kg_eval_bucket(qa),
        "certification_state": certification_state(qa),
        "certification_reason": kp.certification_reason if kp is not None else "",
        "relation_categories": relation_categories(qa),
        "primary_relation_category": primary_relation_category(qa),
        "corpus": qa.corpus,
    }


def item_payload(qa: QAItem, source_name: str) -> dict[str, Any]:
    """画面へ配る1件分 (model_dump + 派生欄 + 元ファイル名)。"""
    row = qa.model_dump(mode="json")
    row.update(kg_derived_fields(qa))
    row["_source"] = source_name
    return row


def reviewed_root(data_root: Path, reviewed_dir: Optional[Path] = None) -> Path:
    """レビュー結果を置く根 (既定は data_root/reviewed)。"""
    if reviewed_dir is not None:
        return Path(reviewed_dir).resolve()
    return Path(data_root).resolve() / REVIEWED_DIR_NAME


def data_root_for_reviewed_dir(reviewed_dir: Path) -> Path:
    """保存先ディレクトリから data 置き場を逆算する。

    Streamlit 版は `--out data/reviewed` / `--reviewed-out data/reviewed` の形で
    保存先だけを受け取るので、データセット名を掘るための根をここから戻す。
    """
    p = Path(reviewed_dir)
    return p.parent if p.name == REVIEWED_DIR_NAME else p


def review_mirror_path(
    data_root: Path, src: Path, *, reviewed_dir: Optional[Path] = None,
) -> Path:
    """レビュー結果の保存先 (元ファイルのデータセットごとに分ける)。

    **人手のレビュー結果の置き場はこの関数だけが決める** (2026-08-08 一本化)。
    以前は `data/reviewed/<ファイル名>` だけで決めていたため、別ディレクトリの
    同名ファイル (raw_x/batch_1.jsonl と filtered_x/batch_1.jsonl のような、
    このリポジトリでは標準的な命名) が同じミラーを共有し、一方のレビュー結果を
    もう一方が読み込む・上書きするという破壊が起きていた。しかも Web 側だけ
    入れ子規約へ移った結果、同じ QA の判定が Streamlit からは見えず次の保存で
    未判定のまま上書きされていた (監査 rank 3)。
    データセット (data からの相対ディレクトリ) をミラー側にも掘る。
    """
    root = Path(data_root).resolve()
    out_dir = reviewed_root(root, reviewed_dir)
    if _is_within(Path(src).parent, out_dir):
        return src  # すでに保存先の配下 (レビュー済みファイルを直接開いている)
    try:
        rel_dir = Path(src).resolve().parent.relative_to(root)
    except ValueError:
        rel_dir = Path()
    return out_dir / rel_dir / Path(src).name


def legacy_review_mirror_path(
    data_root: Path, src: Path, *, reviewed_dir: Optional[Path] = None,
) -> Path:
    """旧レイアウト (data/reviewed/<ファイル名>)。読み込み時のみ後方互換で見る。

    平たい旧配置に既存のレビュー結果が残っているので、書き出しは新レイアウトへ
    寄せつつ、土台として読むのは続ける。
    """
    return reviewed_root(data_root, reviewed_dir) / Path(src).name


def find_review_mirror(src: Path) -> Optional[Path]:
    """src に対して load_items が差し替えて読むミラーがあれば返す (無ければ None)。

    data 置き場は src の祖先のうち reviewed/ を直下に持つ最も近いものとみなす。
    `rageval-rag certify` は元ファイルだけを書き換えるので、ミラーがあると Web 版
    (ミラーを読む) と Streamlit 版 (元ファイルを読む) で状態が食い違う。CLI が
    これで警告を出す (2026-11-14)。差し替えの規則は load_items と同じ。
    """
    src = Path(src).resolve()
    for root in src.parents:
        if not (root / REVIEWED_DIR_NAME).is_dir():
            continue
        mirror = review_mirror_path(root, src)
        if mirror == src:
            return None
        if mirror.exists():
            return mirror
        legacy = legacy_review_mirror_path(root, src)
        return legacy if legacy.exists() else None
    return None


def load_items(
    data_root: Path, rel: str, track: str = "all",
) -> dict[str, Any]:
    """QA を読み込んで JSON 化する。

    - 各ファイルについてレビュー済みミラーがあればそちらを読む
      (新レイアウト data/reviewed/<データセット>/<名前> を優先し、
       無ければ旧レイアウト data/reviewed/<名前> にフォールバック)。
    - パースに失敗した行はスキップして件数だけ返す。
    """
    files = resolve_paths(data_root, rel)
    items: list[dict[str, Any]] = []
    skipped: dict[str, int] = {}
    reviewed_override: list[str] = []
    id_counts: dict[str, int] = {}
    for f in files:
        source = f
        mirror = review_mirror_path(data_root, f)
        if mirror != f:  # 元ファイル自体が reviewed/ 配下なら差し替えない
            legacy = legacy_review_mirror_path(data_root, f)
            if mirror.exists():
                source = mirror
                reviewed_override.append(f.name)
            elif legacy.exists():
                source = legacy
                reviewed_override.append(f.name)
        with source.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    qa = QAItem.model_validate_json(line)
                except Exception:
                    skipped[f.name] = skipped.get(f.name, 0) + 1
                    continue
                is_kg = qa.kg_query_type is not None or qa.kg_novelty is not None
                if track == "general" and is_kg:
                    continue
                if track == "kg_poc" and not is_kg:
                    continue
                items.append(item_payload(qa, f.name))
                id_counts[qa.qa_id] = id_counts.get(qa.qa_id, 0) + 1
    return {
        "items": items,
        "skipped": skipped,
        "reviewed_override": reviewed_override,
        "files": [f.name for f in files],
        # 同一バッチの派生ファイル (.enriched / .rag_verified 等) を丸ごと読むと
        # 同じ問いが重複する。UI が注意を出せるよう個数を返す。
        "duplicate_qa_ids": sum(1 for n in id_counts.values() if n > 1),
    }


# ---------------- チャンク索引と根拠照合 ----------------

_chunk_cache: dict[str, tuple[float, dict, dict, dict]] = {}


def _dir_signature(path: Path) -> float:
    sig = 0.0
    for f in path.glob("*.jsonl"):
        try:
            sig = max(sig, f.stat().st_mtime)
        except OSError:
            continue
    return sig


def _load_chunk_index(chunks_dir: Path) -> tuple[dict, dict, dict]:
    """(doc_id, page) → [Chunk], chunk_id → Chunk, doc_id → [Chunk] の3索引。"""
    key = str(chunks_dir.resolve())
    sig = _dir_signature(chunks_dir)
    cached = _chunk_cache.get(key)
    if cached and cached[0] == sig:
        return cached[1], cached[2], cached[3]
    if not chunks_dir.exists():
        empty: tuple[dict, dict, dict] = ({}, {}, {})
        _chunk_cache[key] = (sig, *empty)
        return empty
    chunks = load_chunks(chunks_dir)
    by_doc_page: dict[tuple, list[Chunk]] = {}
    by_doc: dict[str, list[Chunk]] = {}
    for c in chunks:
        by_doc_page.setdefault((c.doc_id, c.page), []).append(c)
        by_doc.setdefault(c.doc_id, []).append(c)
    by_chunk_id = {c.chunk_id: c for c in chunks}
    _chunk_cache[key] = (sig, by_doc_page, by_chunk_id, by_doc)
    return by_doc_page, by_chunk_id, by_doc


def _resolve_anchor_chunks(rationales: list[dict], chunks_dir: Path) -> list[Chunk]:
    """rationale ごとに、対応するチャンクを1つ選ぶ (review_app と同じ方針)。

    候補が複数あるときは引用 (text) を逐語で含むチャンクを優先する。
    """
    by_doc_page, by_chunk_id, by_doc = _load_chunk_index(chunks_dir)
    out: list[Chunk] = []
    seen: set[str] = set()
    for r in rationales:
        doc_id = r.get("doc_id") or ""
        page = r.get("page")
        chunk_id = r.get("chunk_id")
        norm_doc = _CHUNK_SUFFIX_RE.sub("", doc_id)
        candidates: list[Chunk] = (
            ([by_chunk_id[chunk_id]] if chunk_id and chunk_id in by_chunk_id else [])
            or by_doc_page.get((doc_id, page))
            or by_doc_page.get((norm_doc, page))
            or ([by_chunk_id[doc_id]] if doc_id in by_chunk_id else [])
            or by_doc.get(norm_doc, [])
        )
        if not candidates:
            continue
        needle = _norm(r.get("text") or "")
        best = next(
            (c for c in candidates if needle and needle in _norm(c.text)),
            candidates[0],
        )
        if best.chunk_id not in seen:
            out.append(best)
            seen.add(best.chunk_id)
    return out


def _stripped_to_orig_map(text: str) -> list[int]:
    """空白除去後の位置 k → 元テキストでの位置、の対応表。"""
    mapping: list[int] = []
    for i, ch in enumerate(text):
        if not ch.isspace():
            mapping.append(i)
    return mapping


def _find_spans(chunk_text: str, rationales: list[dict]) -> list[list[int]]:
    """rationale.text が chunk_text 中に現れる範囲 [start, end) を列挙する。

    まず逐語一致、無ければ空白無視の一致で探す。重なりはマージ。
    """
    spans: list[list[int]] = []
    stripped = _norm(chunk_text)
    mapping = _stripped_to_orig_map(chunk_text)
    for r in rationales:
        needle_raw = r.get("text") or ""
        if len(needle_raw) < 4:
            continue
        idx = chunk_text.find(needle_raw)
        if idx >= 0:
            spans.append([idx, idx + len(needle_raw)])
            continue
        needle = _norm(needle_raw)
        if not needle:
            continue
        sidx = stripped.find(needle)
        if sidx < 0:
            continue
        start = mapping[sidx]
        end_stripped = sidx + len(needle) - 1
        end = mapping[end_stripped] + 1 if end_stripped < len(mapping) else len(chunk_text)
        spans.append([start, end])
    spans.sort()
    merged: list[list[int]] = []
    for s in spans:
        if merged and s[0] <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], s[1])
        else:
            merged.append(list(s))
    return merged


def resolve_evidence(
    data_root: Path, chunks_rel: str, rationales: list[dict],
) -> dict[str, Any]:
    """根拠チャンクの解決 + 逐語一致チェック + ハイライト範囲の計算。

    chunks_rel が "auto" のときは data/ 配下の chunks* を順に照合し、
    引用が最も多く一致するディレクトリを自動で選ぶ。明示指定でも全滅した
    場合は他のディレクトリへフォールバックする (どれを使ったかは
    used_chunks_dir で返す)。
    """
    root = data_root.resolve()
    candidates: list[str] = []
    if chunks_rel and chunks_rel != "auto":
        candidates.append(chunks_rel)
    if root.exists():
        for d in sorted(root.iterdir()):
            if (
                d.is_dir()
                and d.name.startswith("chunks")
                and d.name not in candidates
                and any(d.glob("*.jsonl"))
            ):
                candidates.append(d.name)
    if not candidates:
        candidates.append(chunks_rel or "chunks")

    best: dict[str, Any] | None = None
    best_key = (-1, -1)
    for name in candidates:
        result = _resolve_evidence_in_dir(root, name, rationales)
        matched = sum(1 for r in result["rationales"] if r["matched"])
        key = (matched, len(result["chunks"]))
        if key > best_key:
            best, best_key = result, key
        if result["all_match"]:
            best = result
            break
    assert best is not None
    return best


def _resolve_evidence_in_dir(
    root: Path, chunks_rel: str, rationales: list[dict],
) -> dict[str, Any]:
    chunks_dir = (root / chunks_rel).resolve()
    if not _is_within(chunks_dir, root):
        raise ServiceError(f"data ディレクトリの外は参照できません: {chunks_rel}")

    # 照合は evidence.match_rationales に一本化する。引用ごとに、その引用が
    # 名乗る文書の中だけで探すので、(a) doc A の引用が doc B の本文にあるだけで
    # 合格表示になる、(b) チャンクを連結した境界での偶然一致、の2つを防ぐ
    # (どちらも実データで再現していた)。
    _, by_chunk_id, _ = _load_chunk_index(chunks_dir)
    all_chunks = list(by_chunk_id.values())
    matches = match_rationales(rationales, all_chunks)
    anchors = matched_chunks(matches)

    rationale_results = []
    all_match = bool(matches)
    for m in matches:
        if not m.matched:
            all_match = False
        rationale_results.append({
            "doc_id": m.doc_id,
            "page": rationales[m.index].get("page") if m.index < len(rationales) else None,
            "text": m.text,
            "matched": m.matched,
        })

    # ハイライトは「そのチャンクに一致した引用」だけを当てる (他文書の引用で
    # 黄色が付く誤表示を防ぐ)。
    texts_by_chunk: dict[str, list[str]] = {}
    for m in matches:
        if m.matched and m.chunk is not None:
            texts_by_chunk.setdefault(m.chunk.chunk_id, []).append(m.text)

    chunk_payload = []
    for c in anchors:
        chunk_payload.append({
            "chunk_id": c.chunk_id,
            "doc_id": c.doc_id,
            "page": c.page,
            "section_path": c.section_path,
            "text": c.text,
            "spans": find_spans(c.text, texts_by_chunk.get(c.chunk_id, [])),
        })
    return {
        "chunks": chunk_payload,
        "rationales": rationale_results,
        "all_match": all_match,
        "chunks_found": bool(anchors),
        "used_chunks_dir": chunks_rel,
    }


# ---------------- レビュー保存 ----------------

def save_review(
    data_root: Path,
    rel: str,
    source_name: str,
    qa_id: str,
    status: str,
    reviewer: str,
    question: Optional[str] = None,
    answer: Optional[str] = None,
) -> dict[str, Any]:
    """1件のレビュー判定を data/reviewed/<データセット>/<元ファイル名> に書き出す。

    - 既にミラーがあればそれを土台に、無ければ元ファイルを土台にする
      (旧レイアウト data/reviewed/<元ファイル名> があればそれも土台候補にする)
    - 対象行だけを書き換え、他の行 (旧スキーマ行も含む) はそのまま写す
    """
    if status not in ("accepted", "edited", "rejected", "pending"):
        raise ServiceError(f"不正な status: {status}")
    files = resolve_paths(data_root, rel)
    target_file = next((f for f in files if f.name == source_name), None)
    if target_file is None:
        raise ServiceError(f"対象ファイルが見つかりません: {source_name}")

    mirror = review_mirror_path(data_root, target_file)
    legacy = legacy_review_mirror_path(data_root, target_file)
    if mirror == target_file:
        base = target_file  # reviewed/ 配下を直接開いている
    elif mirror.exists():
        base = mirror
    elif legacy.exists():
        base = legacy      # 旧レイアウトの続きから (書き出しは新レイアウトへ)
    else:
        base = target_file

    out_lines: list[str] = []
    updated: Optional[dict[str, Any]] = None
    with base.open("r", encoding="utf-8") as fh:
        for line in fh:
            raw = line.rstrip("\n")
            if not raw.strip():
                continue
            try:
                obj = json.loads(raw)
            except Exception:
                out_lines.append(raw)
                continue
            if obj.get("qa_id") != qa_id or updated is not None:
                out_lines.append(raw)
                continue
            qa = QAItem.model_validate_json(raw)
            qa.review_status = status  # type: ignore[assignment]
            if question is not None:
                qa.question = question
            if answer is not None:
                qa.answer = answer
            qa.reviewed_by = reviewer
            qa.reviewed_at = datetime.now()
            # 画面は返り値で行を差し替えるので、読み込み時と同じ派生欄を載せる
            updated = item_payload(qa, target_file.name)
            out_lines.append(qa.model_dump_json())
    if updated is None:
        raise ServiceError(f"qa_id が見つかりません: {qa_id} (in {base.name})")

    # 書き込み先は常にミラー (元ファイルは書き換えない)。
    # ただし reviewed/ 内のファイルを直接開いている場合は mirror == target_file。
    dest = mirror
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("w", encoding="utf-8") as fh:
        for ln in out_lines:
            fh.write(ln + "\n")
    return updated
