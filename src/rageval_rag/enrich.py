"""根拠チャンクの特定: rationale.chunk_id の機械補完 (決定論・LLM不要)。

生成 LLM は根拠 (rationale) に doc_id と引用本文しか書かないことが多い。
引用を逐語で含むチャンクを evidence.match_rationales で探し、見つかった
根拠に chunk_id を埋める。これにより後段の answer-grounding (leave-one-out) が
同一文書内の複数チャンクを別々の根拠単位として扱える (chunk_id 無しだと
doc 単位に潰れて検査が素通りする)。pipeline は answer-grounding の前に必ず掛ける。

照合は「引用が名乗る文書の中だけ」で行い、既に chunk_id がある根拠は書き換えない。
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Optional

from .chunker import load_chunks
from .evidence import EvidenceIndex, match_rationales
from .schema import Chunk, QAItem


def fill_rationale_chunk_ids(
    qa: QAItem,
    chunks: Iterable[Chunk],
    *,
    index: Optional[EvidenceIndex] = None,
) -> int:
    """引用を逐語で含むチャンクが見つかった根拠に chunk_id を埋める。埋めた件数を返す。"""
    filled = 0
    for m in match_rationales(qa.rationale, chunks, index=index):
        if not m.matched or m.chunk is None:
            continue
        r = qa.rationale[m.index]
        if not r.chunk_id:
            r.chunk_id = m.chunk.chunk_id
            filled += 1
    return filled


def fill_chunk_ids_batch(
    in_path: Path,
    *,
    chunks_dir: Path,
    out_path: Optional[Path] = None,
) -> Path:
    """JSONL 全 QA の rationale.chunk_id を補完する。out_path 省略時は in-place。"""
    chunks = load_chunks(chunks_dir)
    index = EvidenceIndex.build(chunks)

    qas: list[QAItem] = []
    with in_path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                qas.append(QAItem.model_validate_json(line))

    with_fill = 0
    total_filled = 0
    for qa in qas:
        n = fill_rationale_chunk_ids(qa, chunks, index=index)
        if n:
            with_fill += 1
            total_filled += n

    out = out_path or in_path
    with out.open("w", encoding="utf-8") as f:
        for qa in qas:
            f.write(qa.model_dump_json() + "\n")
    print(f"[enrich] rationale.chunk_id: {with_fill}/{len(qas)} 問で計 {total_filled} 件を補完 → {out}")
    return out
