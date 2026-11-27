"""CLI (typer) の規則そのものを凍結する試験。

ここで守りたいのは「命令側が第2・第3の正本を持ち始める」再発:
  - 既定の生成モデルが命令ごとに別の直値になる (rank 12)
  - 台帳の既定パスを命令側で持ち直す (rank 30)
  - 品質ゲートの合格線を命令側で再宣言する (rank 35)
どれも例外を出さずに結果だけ変える種類の壊れ方なので、値でなく
「どこから引いているか」を試験で押さえる。あわせて、コマンドの一覧と
pipeline の工程の並びを凍結する。
"""

from __future__ import annotations

import inspect
import re
from datetime import datetime
from pathlib import Path

import pytest
from typer.testing import CliRunner

from rageval_rag import cli
from rageval_rag import filter as filter_mod
from rageval_rag import generate as generate_mod
from rageval_rag.schema import (
    Explainability,
    GenerationInfo,
    QAItem,
    RAGVerification,
    Rationale,
    ReasoningComplexity,
    RetrievalDifficulty,
    SourceStructure,
)

runner = CliRunner()


def _command_name(command) -> str:
    return command.name or command.callback.__name__.replace("_", "-")


def _option_default(command_name: str, param: str):
    """登録済み命令の typer.Option 既定値 (OptionInfo.default) を取り出す。"""
    for command in cli.app.registered_commands:
        if _command_name(command) == command_name:
            info = inspect.signature(command.callback).parameters[param].default
            return info.default
    raise AssertionError(f"命令が見つからない: {command_name}")


# ---------------- コマンドの一覧 ----------------

RAG_COMMANDS = {
    "chunk", "discover-patterns", "generate", "pipeline", "filter",
    "answer-grounding", "rag-verify", "review", "stats", "web",
}


def test_registered_commands_are_exactly_the_rag_commands():
    assert {_command_name(c) for c in cli.app.registered_commands} == RAG_COMMANDS


def test_help_lists_every_rag_command():
    result = runner.invoke(cli.app, ["--help"])
    assert result.exit_code == 0, result.output
    for name in RAG_COMMANDS:
        assert name in result.output


def test_no_command_takes_a_track_or_mix_option():
    """作問は25観点だけで、トラックの切り替えや型の配分の選択肢を持たない。"""
    for command in cli.app.registered_commands:
        params = set(inspect.signature(command.callback).parameters)
        assert not params & {"track", "mix"}, _command_name(command)


# ---------------- rank 12: 既定の生成モデル ----------------

# 生成側モデルを既定で決める全ての引数。ここに載っているものは1つ残らず
# _generator_default を指していなければならない
GENERATOR_MODEL_PARAMS = [
    ("discover-patterns", "model"),
    ("generate", "model"),
    ("pipeline", "model"),
    ("rag-verify", "rag_model"),
]


@pytest.mark.parametrize("command,param", GENERATOR_MODEL_PARAMS)
def test_generator_model_defaults_share_one_resolver(command, param):
    assert _option_default(command, param) is cli._generator_default


def test_generator_default_prefers_vllm_model(monkeypatch):
    monkeypatch.setenv("VLLM_MODEL", "on-prem/whatever")
    assert cli._generator_default() == "on-prem/whatever"


def test_generator_default_falls_back_to_one_constant(monkeypatch):
    monkeypatch.delenv("VLLM_MODEL", raising=False)
    monkeypatch.setenv("AZURE_OPENAI_CHAT_DEPLOYMENT_NAME", "azure-deployment")
    # クラウド配備名へは落とさない (生成は件数が多く、設定漏れの課金が痛い)
    assert cli._generator_default() == cli.GENERATOR_MODEL_FALLBACK


def test_no_second_generator_model_literal_in_cli():
    """モデル名の直値が定数以外に現れたら落ちる (rank 12 の再発検出)。"""
    src = Path(cli.__file__).read_text(encoding="utf-8")
    literals = re.findall(r"[\"'][\w./-]*(?:gpt-oss|gemma|qwen|gpt-4)[\w./-]*[\"']", src)
    assert literals.count(f'"{cli.GENERATOR_MODEL_FALLBACK}"') == 1
    # 判定側 (_judge_default の fallback) は別系統なので除外して数える
    others = [lit for lit in literals
              if lit.strip("\"'") not in (cli.GENERATOR_MODEL_FALLBACK, "gpt-4.1", "gpt-4.1-mini")]
    assert others == []


# ---------------- rank 30: 台帳の既定パス ----------------

def test_generate_ledger_defaults_come_from_generate_module():
    """台帳 (異文書対の許可リスト・文書名の別名) の既定は generate の定数が正本。"""
    assert _option_default("generate", "anchor_pairs") == Path(generate_mod.DEFAULT_ANCHOR_PAIRS)
    assert _option_default("generate", "doc_aliases") == Path(generate_mod.DEFAULT_DOC_ALIASES)
    assert _option_default("generate", "seeds") == Path(generate_mod.DEFAULT_SEEDS)


# ---------------- rank 35: 品質ゲートの合格線 ----------------

@pytest.mark.parametrize("param,constant", [
    ("answerability_min", "DEFAULT_ANSWERABILITY_MIN"),
    ("grounding_min", "DEFAULT_GROUNDING_MIN"),
    ("uniqueness_max", "DEFAULT_UNIQUENESS_MAX"),
    ("rationale_grounded_min", "DEFAULT_RATIONALE_GROUNDED_MIN"),
])
def test_filter_thresholds_come_from_filter_module(param, constant):
    assert _option_default("filter", param) == getattr(filter_mod, constant)


def test_filter_prompt_default_comes_from_filter_module():
    assert _option_default("filter", "prompt") == Path(filter_mod.DEFAULT_PROMPT)


# ---------------- pipeline の工程 ----------------

def _qa(qa_id: str) -> QAItem:
    return QAItem(
        qa_id=qa_id, question="Q?", answer="A",
        rationale=[Rationale(doc_id="d", text="根拠の本文")],
        category=["Reasoning"], aspect=["quantitative_calc"],
        reasoning_complexity=ReasoningComplexity(), retrieval_difficulty=RetrievalDifficulty(),
        source_structure=SourceStructure(),
        explainability=Explainability(evidence_strictness="hier-ref"),
        retrieval_level="Easy", answer_level="Easy", difficulty_rationale="x",
        generation=GenerationInfo(model="m", prompt_version="v", generated_at=datetime.now()),
    )


def test_pipeline_runs_the_rag_stages_in_order(tmp_path, monkeypatch):
    """generate → filter → 根拠チャンクの特定 → answer-grounding → rag-verify の5工程。

    answer-grounding には検索難易度の補正 (sync_difficulty=True) を渡す。
    """
    calls: list[str] = []

    def fake_generate(*, chunks_dir, out_dir, n, model, seed, **kw):
        calls.append("generate")
        assert not kw, kw
        out_dir.mkdir(parents=True, exist_ok=True)
        raw = out_dir / "batch_x.jsonl"
        raw.write_text(_qa("q1").model_dump_json() + "\n", encoding="utf-8")
        return raw

    def fake_filter(*, raw_path, out_dir, chunks_dir, judge_model, out_path, **kw):
        calls.append("filter")
        out_path.write_text(raw_path.read_text(encoding="utf-8"), encoding="utf-8")
        return out_path

    def fake_fill(in_path, *, chunks_dir, **kw):
        calls.append("fill_chunk_ids")
        return in_path

    def fake_grounding(in_path, *, judge_model, out_path, sync_difficulty, **kw):
        calls.append(f"answer_grounding(sync_difficulty={sync_difficulty})")
        return out_path

    def fake_rag_verify(*, in_path, chunks_dir, top_k, rag_model, judge_model, **kw):
        calls.append("rag_verify")
        qa = _qa("q1")
        qa.rag_verification = RAGVerification(
            top_k=top_k, retrieved_chunk_ids=[], rag_answer="A", answer_match="match",
            rag_model=rag_model, judge_model=judge_model, verified_at=datetime.now(),
        )
        in_path.write_text(qa.model_dump_json() + "\n", encoding="utf-8")
        return in_path

    monkeypatch.setattr(cli, "generate_batch", fake_generate)
    monkeypatch.setattr(cli, "filter_batch", fake_filter)
    monkeypatch.setattr(cli, "rag_verify_batch", fake_rag_verify)
    monkeypatch.setattr("rageval_rag.enrich.fill_chunk_ids_batch", fake_fill)
    monkeypatch.setattr("rageval_rag.answer_grounding.grounding_batch", fake_grounding)

    result = runner.invoke(cli.app, [
        "pipeline", "--chunks", str(tmp_path / "chunks"), "--out", str(tmp_path / "run"),
        "--n", "1", "--model", "gen", "--judge-model", "judge",
    ])
    assert result.exit_code == 0, result.output
    assert calls == [
        "generate", "filter", "fill_chunk_ids",
        "answer_grounding(sync_difficulty=True)", "rag_verify",
    ]
    assert "5/5 rag-verify 済み" in result.output
