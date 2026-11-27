"""Typer-based CLI entry point.

Usage:
    rageval-rag chunk    --docs data/docs/ --out data/chunks/
    rageval-rag generate --chunks data/chunks/ --n 10 --out data/raw/
    rageval-rag filter   --in data/raw/batch_xxx.jsonl --out data/filtered/ --chunks data/chunks/
    rageval-rag review   --in data/filtered/batch_xxx.jsonl
    rageval-rag pipeline --chunks data/chunks/ --out data/run_x/ --n 25
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Optional

import typer
from dotenv import load_dotenv

from .chunker import (
    DISCOVERED_PATTERNS_PATH,
    chunk_directory,
    discover_patterns,
    load_chunks,
)
from .filter import (
    DEFAULT_ANSWERABILITY_MIN,
    DEFAULT_GROUNDING_MIN,
    DEFAULT_PROMPT as DEFAULT_JUDGE_PROMPT,
    DEFAULT_RATIONALE_GROUNDED_MIN,
    DEFAULT_UNIQUENESS_MAX,
    filter_batch,
)
from .generate import (
    DEFAULT_ANCHOR_PAIRS,
    DEFAULT_DOC_ALIASES,
    DEFAULT_SEEDS,
    generate_batch,
)
from .rag_verify import DEFAULT_TOP_K, rag_verify_batch

load_dotenv()

# Windows コンソール (cp932) で「—」等の記号を含むログが UnicodeEncodeError で
# 工程全体を落とさないよう、符号化できない文字は置換して出力する。
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(errors="replace")
    except Exception:
        pass

app = typer.Typer(add_completion=False, no_args_is_help=True)


def _halt_on_unverified(path: Path, stage: str, allow_partial: bool, is_unverified) -> None:
    """工程の切れ目で未判定が残っていないか確かめ、残っていれば止める。

    障害のまま次工程へ進むと「未判定」が集計から静かに漏れ、全件検証済みの
    ように見えてしまう。--allow-partial なら警告だけで続行する。
    """
    from .schema import QAItem
    bad = [
        qa.qa_id for qa in (
            QAItem.model_validate_json(l)
            for l in path.read_text(encoding="utf-8").splitlines() if l.strip()
        ) if is_unverified(qa)
    ]
    if not bad:
        return
    msg = (f"[pipeline] {stage}: {len(bad)} 件が未判定のままです "
           f"(例: {bad[:3]})。判定サーバの状態を確認して当該工程を流し直してください")
    if allow_partial:
        typer.echo(msg + " — --allow-partial のため続行します")
        return
    typer.echo(msg, err=True)
    raise typer.Exit(1)


def _judge_default(fallback: str) -> str:
    """判定モデルの既定値。JUDGE_MODEL (オンプレ判定サーバ) があれば最優先、
    無ければ従来どおり Azure 配備名 → fallback の順で解決する。"""
    return os.getenv("JUDGE_MODEL") or os.getenv("AZURE_OPENAI_CHAT_DEPLOYMENT_NAME", fallback)


# 生成側モデルの既定値はここだけに書く。以前は同じ VLLM_MODEL に対する既定名が
# 2種類 (gpt-oss-120b / gemma-4-26B-A4B-it) で6箇所に散っており、VLLM_MODEL を
# 外した実行や片方だけ --model を指定した実行で、作問のモデルと RAG の回答を
# 作るモデルが静かに別になっていた (2026-08-08)。値は「完全オンプレ
# (生成・判定 Gemma :8000)」の構成に合わせる。
GENERATOR_MODEL_FALLBACK = "google/gemma-4-26B-A4B-it"


def _generator_default() -> str:
    """生成・RAG 回答に使うモデルの既定値。

    VLLM_MODEL (オンプレ推論サーバ) を最優先し、無ければ配備中のモデル名に落とす。
    判定側 _judge_default と違い Azure 配備名へは落とさない — 生成は件数が多く、
    設定漏れで黙ってクラウドへ出ると費用が跳ねるため (オンプレ完結・費用最小)。
    """
    return os.getenv("VLLM_MODEL") or GENERATOR_MODEL_FALLBACK


@app.command()
def chunk(
    docs: Path = typer.Option(Path("data/docs"), help="Source docs directory"),
    out: Path = typer.Option(Path("data/chunks"), help="Output chunks directory"),
    chunk_size: int = typer.Option(800),
    chunk_overlap: int = typer.Option(100),
    pdf_backend: str = typer.Option(
        "auto", "--pdf-backend",
        help="PDF preprocessing backend: 'auto' (Azure DI if env set, else pypdf), 'pypdf', or 'azure_di'",
    ),
) -> None:
    """Split .txt/.md/.pdf docs into chunks (JSONL per doc)."""
    stats = chunk_directory(
        docs, out,
        chunk_size=chunk_size, chunk_overlap=chunk_overlap,
        pdf_backend=pdf_backend,
    )
    for doc_id, count in stats.items():
        typer.echo(f"  {doc_id}: {count} chunks")
    typer.echo(f"Total: {sum(stats.values())} chunks across {len(stats)} docs")


@app.command("discover-patterns")
def discover_patterns_cmd(
    chunks: Path = typer.Option(Path("data/chunks"), help="Chunks directory"),
    model: str = typer.Option(
        _generator_default,
        help="LLM model to use for discovery",
    ),
    max_chars: int = typer.Option(12000, help="Max sample chars sent to LLM"),
    rechunk: bool = typer.Option(
        False, "--rechunk/--no-rechunk",
        help="After discovery, re-chunk docs so references is repopulated with new patterns",
    ),
    docs: Path = typer.Option(Path("data/docs"), help="(only used if --rechunk)"),
) -> None:
    """Discover corpus-specific reference patterns via LLM. One-shot.

    Saves the result to data/chunks/_discovered_patterns.json so that subsequent
    chunk operations pick them up.
    """
    loaded = load_chunks(chunks)
    if not loaded:
        typer.echo(f"No chunks found under {chunks}. Run `rageval-rag chunk` first.")
        raise typer.Exit(1)

    typer.echo(f"Discovering patterns from {len(loaded)} chunks using model={model} ...")
    patterns = discover_patterns(loaded, model=model, max_chars=max_chars)
    typer.echo(f"Accepted {len(patterns)} new patterns → {DISCOVERED_PATTERNS_PATH}:")
    for p in patterns:
        typer.echo(f"  [{p['kind']}] {p['regex']}  e.g. {p['example']!r}  - {p['rationale']}")

    if rechunk:
        typer.echo("Re-chunking docs so references reflect newly discovered patterns ...")
        stats = chunk_directory(docs, chunks)
        for doc_id, count in stats.items():
            typer.echo(f"  {doc_id}: {count} chunks")


@app.command()
def generate(
    chunks: Path = typer.Option(Path("data/chunks"), help="Chunks directory"),
    out: Path = typer.Option(Path("data/raw"), help="Output dir for raw batches"),
    n: int = typer.Option(10, help="Number of QAs to generate"),
    model: str = typer.Option(
        _generator_default,
        help="Generator model (vLLM / Azure / Claude)",
    ),
    seeds: Path = typer.Option(Path(DEFAULT_SEEDS)),
    anchor_pairs: Path = typer.Option(
        DEFAULT_ANCHOR_PAIRS, "--anchor-pairs",
        help="解決済みエッジ台帳 (異文書アンカー対の許可リスト)。無ければ規格番号・明示参照のみで成立",
    ),
    doc_aliases: Path = typer.Option(
        DEFAULT_DOC_ALIASES, "--doc-aliases",
        help="文書名の別名台帳 {doc_id: [名称,…]}。明示参照 (文書名の名指し) の判定に使う",
    ),
    prompt: Optional[Path] = typer.Option(
        None,
        help="Prompt file. Default: prompts/generate.md",
    ),
    seed: int = typer.Option(42),
) -> None:
    """Generate N QA items from anchor chunks (25観点から1問ずつ観点を選ぶ)."""
    generate_batch(
        chunks_dir=chunks,
        out_dir=out,
        n=n,
        model=model,
        prompt_path=prompt,
        seeds_path=seeds,
        seed=seed,
        anchor_pairs_path=anchor_pairs,
        doc_aliases_path=doc_aliases,
    )


@app.command()
def pipeline(
    chunks: Path = typer.Option(..., help="チャンクディレクトリ (生成元かつ照合先)"),
    out: Path = typer.Option(..., help="系統ディレクトリ (原石と全部入りの2ファイルをここに置く)"),
    n: int = typer.Option(25, help="生成する QA 数"),
    model: str = typer.Option(
        _generator_default,
        help="生成・RAG 回答モデル",
    ),
    judge_model: str = typer.Option(
        lambda: _judge_default("gpt-4.1-mini"),
        help="判定モデル (filter / answer-grounding / rag-verify照合)",
    ),
    in_path: Optional[Path] = typer.Option(
        None, "--in", help="既存の raw JSONL から始める (generate を飛ばす)"),
    top_k: int = typer.Option(DEFAULT_TOP_K, help="rag-verify の検索上位件数"),
    seed: int = typer.Option(42),
    allow_partial: bool = typer.Option(
        False, "--allow-partial",
        help="判定失敗が残っていても最後まで流す (既定は失敗を検出したら止めて報告)",
    ),
) -> None:
    """標準パイプライン: generate → filter → 根拠チャンクの特定 → answer-grounding → rag-verify(実測ラベル)。

    成果物は <out>/<batch>.jsonl (原石) と <out>/<batch>.filtered.jsonl (全部入り) の2つだけ。
    filter 以降の全工程は全部入りファイルに in-place で追記され、変種ファイルは増えない。

    判定 (LLM) が失敗した QA はラベルを付けずに残す。既定では工程の切れ目で
    未判定が残っていないかを確かめ、残っていれば止める — 障害のまま先へ進めると
    「未判定」が集計から漏れて、あたかも全件検証済みのように見えるため。
    """
    from .answer_grounding import grounding_batch
    from .enrich import fill_chunk_ids_batch

    # 1. 生成 (または既存 raw)
    if in_path is None:
        raw = generate_batch(
            chunks_dir=chunks, out_dir=out, n=n, model=model, seed=seed,
        )
    else:
        raw = in_path
    typer.echo(f"[pipeline] 1/5 原石: {raw}")

    # 2. 判定フィルタ → 全部入りファイル
    filtered = out / (raw.stem + ".filtered.jsonl")
    filter_batch(
        raw_path=raw, out_dir=out, chunks_dir=chunks,
        judge_model=judge_model, out_path=filtered,
    )
    n_kept = sum(1 for l in filtered.open(encoding="utf-8") if l.strip())
    typer.echo(f"[pipeline] 2/5 フィルタ通過: {n_kept} 問 → {filtered}")
    if n_kept == 0:
        typer.echo("[pipeline] 通過 0 問のため以降の工程を省略")
        return

    # 3. 根拠チャンクの特定 (rationale.chunk_id の補完, 決定論)。
    #    answer-grounding がチャンク単位で leave-one-out を掛けるための前処理
    fill_chunk_ids_batch(filtered, chunks_dir=chunks)
    typer.echo("[pipeline] 3/5 根拠チャンクの特定済み")

    # 4. answer-grounding (leave-one-out) + 検索難易度の multi_doc / multi_chunk の補正
    grounding_batch(filtered, judge_model=judge_model, out_path=filtered, sync_difficulty=True)
    typer.echo("[pipeline] 4/5 answer-grounding 済み")

    _halt_on_unverified(filtered, "answer-grounding", allow_partial,
                        lambda qa: bool(qa.answer_grounding and qa.answer_grounding.errors))

    # 5. rag-verify (実測ラベル反映込み)
    rag_verify_batch(
        in_path=filtered, chunks_dir=chunks, top_k=top_k,
        rag_model=model, judge_model=judge_model,
    )
    _halt_on_unverified(filtered, "rag-verify", allow_partial,
                        lambda qa: qa.rag_verification is None
                        or not qa.rag_verification.judge_ok)
    typer.echo(f"[pipeline] 5/5 rag-verify 済み — 全部入り: {filtered}")


@app.command("filter")
def filter_cmd(
    in_path: Path = typer.Option(..., "--in", help="Raw JSONL path"),
    out: Path = typer.Option(Path("data/filtered"), help="Output dir"),
    chunks: Path = typer.Option(Path("data/chunks")),
    model: str = typer.Option(
        lambda: _judge_default("gpt-4.1-mini"),
        help="Judge model (Azure deployment name, vLLM model, or Claude id)",
    ),
    prompt: Path = typer.Option(Path(DEFAULT_JUDGE_PROMPT)),
    # 合格線の正本は filter.py の DEFAULT_*。命令側で直値を再宣言すると、
    # filter の既定を動かしても CLI 経由だけ旧値のまま走り、同じデータに
    # 2つの合格線ができる (pipeline は filter 側の既定を使う) — 2026-08-08
    answerability_min: float = typer.Option(DEFAULT_ANSWERABILITY_MIN),
    grounding_min: float = typer.Option(DEFAULT_GROUNDING_MIN),
    uniqueness_max: float = typer.Option(DEFAULT_UNIQUENESS_MAX),
    skip_uniqueness: bool = typer.Option(False, help="Skip embedding-based dedup"),
    skip_leakage: bool = typer.Option(False, help="Don't reject QAs with leakage=fail (judge is conservative)"),
    rationale_grounded_min: float = typer.Option(
        DEFAULT_RATIONALE_GROUNDED_MIN,
        help="Min fraction of rationale entries verifiable as chunk substrings. "
             "0.5 = 半数以上が逐語必須 (既定)。1.0 = 全件逐語必須。0.0 = 無効化。",
    ),
    reject_too_easy: bool = typer.Option(
        False, "--reject-too-easy",
        help="filter_scores.difficulty_match=='too_easy' の QA を棄却",
    ),
    require_rag_fail: bool = typer.Option(
        False, "--require-rag-fail",
        help="rag_verification.answer_match=='no_match' のものだけ残す "
             "(vector RAG で解けない問いの抽出)。rag-verify 未実行なら警告して無視",
    ),
    require_rag_hit: bool = typer.Option(
        False, "--require-rag-hit",
        help="rag_verification.answer_match=='match' のものだけ残す "
             "(vector RAG で解ける問いの sanity-check 用)",
    ),
    require_rationale_retrieved: bool = typer.Option(
        False, "--require-rationale-retrieved",
        help="rag_verification.retrieval_hit_chunk=True (根拠本文を逐語で含むチャンクが"
             "上位 k に入った) のものだけ残す。旧 JSONL は retrieval_hit (文書一致) で代用",
    ),
) -> None:
    """Apply 6-perspective judge scoring + threshold filter + dedup."""
    if require_rag_fail and require_rag_hit:
        typer.echo(
            "[filter] ERROR: --require-rag-fail と --require-rag-hit は相反します "
            "(no_match と match の両方は満たせず、全件 drop されます)",
            err=True,
        )
        raise typer.Exit(2)
    filter_batch(
        raw_path=in_path,
        out_dir=out,
        chunks_dir=chunks,
        judge_model=model,
        prompt_path=prompt,
        answerability_min=answerability_min,
        grounding_min=grounding_min,
        uniqueness_max=uniqueness_max,
        compute_uniqueness=not skip_uniqueness,
        require_leakage_pass=not skip_leakage,
        rationale_grounded_min=rationale_grounded_min,
        reject_too_easy=reject_too_easy,
        require_rag_fail=require_rag_fail,
        require_rag_hit=require_rag_hit,
        require_rationale_retrieved=require_rationale_retrieved,
    )


@app.command("answer-grounding")
def answer_grounding_cmd(
    in_path: Path = typer.Option(..., "--in", help="JSONL of QAs (must have rationale)"),
    out_path: Optional[Path] = typer.Option(None, "--out", help="Output JSONL"),
    judge_model: str = typer.Option(
        lambda: _judge_default("gpt-4.1"),
        help="Leave-one-out judge model",
    ),
    prompt: Path = typer.Option(Path("prompts/answer_grounding.md")),
    sync_difficulty: bool = typer.Option(
        False, "--sync-difficulty/--no-sync-difficulty",
        help="検索難易度の multi_doc / multi_chunk を根拠の実態から計算し直す (pipeline は常に有効)",
    ),
) -> None:
    """各 rationale の doc を leave-one-out で伏せて、answer の固有値が決まるかを judge LLM で判定。

    複数根拠の問いが「全 doc が answer に必要 (どの doc を伏せても answer が決まらない)」
    かを意味的に確認する。結果は qa.answer_grounding に永続化される。
    """
    from .answer_grounding import grounding_batch
    grounding_batch(
        in_path=in_path,
        out_path=out_path,
        judge_model=judge_model,
        prompt_path=prompt,
        sync_difficulty=sync_difficulty,
    )


@app.command("rag-verify")
def rag_verify_cmd(
    in_path: Path = typer.Option(..., "--in", help="JSONL of QAs to verify"),
    out_path: Optional[Path] = typer.Option(None, "--out", help="Output JSONL (default: overwrite --in)"),
    chunks: Path = typer.Option(Path("data/chunks"), help="Chunks dir (検索対象)"),
    top_k: int = typer.Option(DEFAULT_TOP_K, help="検索結果の上位件数"),
    rag_model: str = typer.Option(
        _generator_default,
        help="検索結果を context に回答するモデル (vector RAG 本番想定モデル)",
    ),
    judge_model: str = typer.Option(
        lambda: _judge_default("gpt-4.1-mini"),
        help="候補回答と ground truth を照合するモデル",
    ),
    prompt: Path = typer.Option(Path("prompts/rag_verify.md")),
    update_labels: bool = typer.Option(
        True, "--update-labels/--no-update-labels",
        help="実測 (hit_chunk/hit_doc) から retrieval_level を上書きする (履歴は difficulty_rationale に残る)",
    ),
) -> None:
    """vector RAG が解けるかを ground truth として測り rag_verification を後付け。

    質問を埋め込み → top-k チャンク取得 → そのチャンクだけを根拠に rag_model が回答
    → judge_model が ground truth と照合し match/partial/no_match を返す。
    """
    rag_verify_batch(
        in_path=in_path,
        out_path=out_path,
        chunks_dir=chunks,
        top_k=top_k,
        rag_model=rag_model,
        judge_model=judge_model,
        prompt_path=prompt,
        update_labels=update_labels,
    )


def _launch_review_ui(in_path: str, out: Path, chunks: Path, reviewer: str) -> None:
    module_path = Path(__file__).resolve().parent / "review_app.py"
    cmd = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(module_path),
        "--",
        "--in",
        in_path,
        "--out",
        str(out),
        "--chunks",
        str(chunks),
        "--reviewer",
        reviewer,
    ]
    subprocess.run(cmd, check=False)


@app.command()
def review(
    in_path: str = typer.Option(..., "--in", help="Filtered JSONL path or glob"),
    out: Path = typer.Option(Path("data/reviewed"), help="Output dir"),
    chunks: Path = typer.Option(Path("data/chunks"), help="Chunks dir (for anchor display)"),
    reviewer: str = typer.Option("unknown"),
) -> None:
    """Launch the Streamlit review UI."""
    _launch_review_ui(in_path, out, chunks, reviewer)


def _launch_stats_ui(
    in_path: str, reviewed_out: Path, chunks: Path, reviewer: str,
) -> None:
    module_path = Path(__file__).resolve().parent / "stats_app.py"
    cmd = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(module_path),
        "--",
        "--in",
        in_path,
        "--reviewed-out",
        str(reviewed_out),
        "--chunks",
        str(chunks),
        "--reviewer",
        reviewer,
    ]
    subprocess.run(cmd, check=False)


@app.command()
def stats(
    in_path: str = typer.Option(
        "data/raw", "--in", help="QA JSONL file, directory, or glob (any stage)"
    ),
    reviewed_out: Path = typer.Option(Path("data/reviewed"), "--reviewed-out",
        help="レビュー保存先 (レビュータブ用)"),
    chunks: Path = typer.Option(Path("data/chunks"), "--chunks",
        help="チャンクディレクトリ (元チャンク表示用)"),
    reviewer: str = typer.Option("unknown", "--reviewer"),
) -> None:
    """Launch the Streamlit dashboard (レビュータブ統合)."""
    _launch_stats_ui(in_path, reviewed_out, chunks, reviewer)


@app.command()
def web(
    port: int = typer.Option(8765, help="待ち受けポート"),
    host: str = typer.Option("127.0.0.1", help="待ち受けホスト"),
    data_root: Path = typer.Option(Path("data"), "--data-root",
        help="データ置き場 (dataset/chunks/reviewed をこの下から探す)"),
    reviewer: str = typer.Option("unknown", help="レビュー保存時の reviewed_by 既定値"),
    open_browser: bool = typer.Option(True, "--open/--no-open",
        help="起動時にブラウザを開くか"),
) -> None:
    """React 版 Web UI (ダッシュボード + レビュー) を起動する。

    データセット・チャンクディレクトリは画面上で切り替えられる。
    レビューの書き込み先は Streamlit 版と同じ data/reviewed/<元ファイル名>。
    """
    from .webapi.app import run_server
    run_server(
        host=host, port=port, data_root=data_root,
        reviewer=reviewer, open_browser=open_browser,
    )


if __name__ == "__main__":
    app()
