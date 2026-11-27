"""Stage 1: Generate QA items from anchor chunk groups using an LLM (R1 plan)."""

from __future__ import annotations

import hashlib
import json
import random
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Optional

from pydantic import ValidationError

from .aspects import (
    ALL_ASPECTS,
    ASPECT_BAD_PATTERNS,
    ASPECT_DESCRIPTIONS,
    ASPECT_EXAMPLES,
    ASPECT_GOOD_EXAMPLES,
    ASPECT_TO_CATEGORY,
)
from .chunker import load_chunks
from .llm import LLMError, generate as llm_generate
from .prompts import load_prompt, render
from . import sampling as _sampling
from .evidence import normalize_rationale_ids
from .sampling import (
    DEFAULT_ANCHOR_PAIRS_PATH,
    DEFAULT_DOC_ALIASES_PATH,
    DEFAULT_STANDARD_PREFIXES_PATH,
    SEEDS_DIR,
    AnchorSampler,
    compute_embeddings,
    compute_retrieval_difficulty,
    load_cross_doc_policy,
    score_retrieval_level,
)
from .schema import Chunk, GenerationInfo, QAItem

DEFAULT_PROMPT = "prompts/generate.md"
# 種と台帳の既定パスは sampling.SEEDS_DIR の1定義から作る。台帳を読む側と
# 別々に直書きしていたため、コーパスを替えて台帳を作り直すと「CLI 経由だけ新台帳・
# filter/enrich は旧台帳」という食い違いが無警告で起きていた (2026-08-08 監査 rank 30)。
# 他モジュール (cli / filter / enrich) はこの名前を引くこと。
DEFAULT_SEEDS = str(SEEDS_DIR / "seeds.json")
DEFAULT_ANCHOR_PAIRS = DEFAULT_ANCHOR_PAIRS_PATH
DEFAULT_DOC_ALIASES = DEFAULT_DOC_ALIASES_PATH
DEFAULT_STANDARD_PREFIXES_LEDGER = DEFAULT_STANDARD_PREFIXES_PATH

# 難易度は乱数では割り当てない。retrieval_level はチャンク組成から決定論的に
# 算出 (sampling.score_retrieval_level)、answer_level は判定LLMが実態から確定する。

# Aspects that need multi-chunk context. Used to decide whether to compute
# embeddings for the batch (avoids the call if no one needs them).
MULTI_CHUNK_ASPECTS = {
    "multi_source_integration",
    "multi_doc_reference",
    "remote_reference",
    "standards_reference",
    "multi_hop",
}


LLMCaller = Callable[..., Any]


def _sample_seeds(seeds_path: Path, rng: random.Random, k: int = 3) -> list[dict]:
    if not seeds_path.exists():
        return []
    data = json.loads(seeds_path.read_text(encoding="utf-8"))
    return rng.sample(data, k=min(k, len(data)))


def _stable_qa_id(question: str, anchors: list[Chunk], aspect: str) -> str:
    key = "+".join(c.chunk_id for c in anchors) + f"::{aspect}::{question}"
    h = hashlib.sha1(key.encode("utf-8")).hexdigest()[:8]
    return f"auto_{h}"


def _build_spec(rng: random.Random) -> dict[str, Any]:
    aspect = rng.choice(list(ALL_ASPECTS))
    category = ASPECT_TO_CATEGORY[aspect]
    return {
        "aspect": aspect,
        "category": category,
    }


def _bump(counter: dict[tuple[str, str], int], key: str, reason: str) -> None:
    """層別 (素材キー × 理由) の件数を1つ増やす。"""
    counter[(key, reason)] = counter.get((key, reason), 0) + 1


def early_skip_reason(sampler_key: str, anchors: list[Chunk]) -> Optional[str]:
    """異文書跨ぎが要る素材キーで、このアンカー組が題として成立しない理由を返す。

    成立するなら None。異 doc 跨ぎが本質の戦略で sampler が単一 doc に縮退した組を
    ここで落とさないと、「multi-doc の問いを作れ」と LLM に頼んでも物理的に成立せず
    偽の多文書問題が量産される。
    例外: 同一文書内の遠隔対を認める戦略 (min_same_doc_gap を持つもの) は、
    位置差がその値以上なら一級素材として通す。
    位置差の出所は sampling 側の戦略定義1箇所だけ — 直値を写すと素材選びと
    食い違って「素材は通したのに生成が黙って捨てる」が起きる (2026-08-08 監査 rank 15)。
    理由は層別に数えるための短い文言で返す。
    """
    if len({c.doc_id for c in anchors}) >= 2:
        return None
    if len(anchors) < 2:
        return "単一doc・アンカー1件"
    required_gap = _sampling.same_doc_gap_for(sampler_key)
    if required_gap is None:
        return "単一doc・同一文書の遠隔対を認めない戦略"
    actual_gap = max(c.position for c in anchors) - min(c.position for c in anchors)
    if actual_gap >= required_gap:
        return None
    return f"単一doc・位置差 {actual_gap} < {required_gap}"


def _format_examples_block(items: list[str], prefix: str = "- ") -> str:
    """Render a list of strings as a bullet block for prompt injection."""
    if not items:
        return "(該当なし)"
    return "\n".join(f"{prefix}{x}" for x in items)


def _format_anchor_chunks_block(anchors: list[Chunk]) -> str:
    n = len(anchors)
    lines = [f"# 元チャンク (n={n})", ""]
    for i, c in enumerate(anchors, 1):
        section = " > ".join(c.section_path) if c.section_path else "(no section)"
        page_str = f"p.{c.page}" if c.page is not None else "p.?"
        lines.append(f"## チャンク{i}: {c.doc_id} ({page_str}, {c.chunk_id}) [section: {section}]")
        if c.references:
            lines.append(f"_参照: {', '.join(c.references)}_")
        lines.append("```")
        lines.append(c.text)
        lines.append("```")
        lines.append("")
    return "\n".join(lines)


def _render_generate_prompt(
    prompt_body: str, anchors: list[Chunk], spec: dict[str, Any], few_shot: list[dict]
) -> str:
    aspect = spec["aspect"]
    primary = anchors[0]
    variables = {
        "anchor_chunks_block": _format_anchor_chunks_block(anchors),
        # legacy single-chunk vars still referenced by some prompt parts
        "doc_id": primary.doc_id,
        "page": primary.page if primary.page is not None else "null",
        "page_or_null": primary.page if primary.page is not None else "null",
        "chunk_id": primary.chunk_id,
        "few_shot": json.dumps(few_shot, ensure_ascii=False, indent=2),
        "aspect": aspect,
        "aspect_description": ASPECT_DESCRIPTIONS.get(aspect, ""),
        "aspect_example": ASPECT_EXAMPLES.get(aspect, ""),
        "aspect_good_examples_block": _format_examples_block(
            ASPECT_GOOD_EXAMPLES.get(aspect, [])
        ),
        "aspect_bad_patterns_block": _format_examples_block(
            ASPECT_BAD_PATTERNS.get(aspect, [])
        ),
        "category": spec["category"],
        "aspect_json": json.dumps([aspect], ensure_ascii=False),
        "category_json": json.dumps([spec["category"]], ensure_ascii=False),
    }
    return render(prompt_body, variables)


def generate_batch(
    chunks_dir: Path,
    out_dir: Path,
    *,
    n: int,
    model: str,
    prompt_path: Optional[Path] = None,
    seeds_path: Path = Path(DEFAULT_SEEDS),
    seed: int = 42,
    llm: Optional[LLMCaller] = None,
    anchor_pairs_path: Optional[Path] = DEFAULT_ANCHOR_PAIRS,
    doc_aliases_path: Optional[Path] = DEFAULT_DOC_ALIASES,
    standard_prefixes_path: Optional[Path] = DEFAULT_STANDARD_PREFIXES_LEDGER,
    min_same_doc_gap: Optional[int] = None,
) -> Path:
    """Generate a batch of QAs (観点は25観点から毎回1つを乱数で選ぶ)。"""
    chunks = load_chunks(chunks_dir)
    if not chunks:
        raise RuntimeError(f"No chunks found under {chunks_dir}")

    prompt_path = prompt_path or Path(DEFAULT_PROMPT)

    rng = random.Random(seed)
    meta, body = load_prompt(str(prompt_path))
    prompt_version = meta.get("prompt_version", "unknown")

    # 素材の採否を動かす設定は、採用値を必ず実行時に出す (後から「いつから変わったか」を
    # 追えるようにするため)。位置差はチャンク粒度が変わると意味自体が変わる。
    if min_same_doc_gap is not None:
        gap = _sampling.set_min_same_doc_gap(min_same_doc_gap)
    else:
        gap = _sampling.remote_reference_gap()
    prefixes = _sampling.apply_standard_prefixes(standard_prefixes_path)
    print(f"[generate] 同一文書内の遠隔参照とみなす位置差: {gap} "
          f"(素材選び・早期棄却・難易度判定で共通) / 規格接頭辞: {'、'.join(prefixes)}")
    if not Path(seeds_path).exists():
        print(f"[generate] 警告: 種 (few-shot) が見つからない ({seeds_path}) — 例示なしで作問する")

    # v3: 文書スコープ規則 — 異文書対はエッジ台帳・規格番号・明示参照でのみ成立。
    # 裸の「第N条」一致で別法令を繋ぐ誤結合 (plant_v15 で 3/25 混入) を素材段階で絶つ。
    policy = load_cross_doc_policy(anchor_pairs_path, doc_aliases_path)
    policy.index_cross_capable(chunks)
    _sampling.CROSS_DOC_POLICY = policy
    print(f"[generate] 文書スコープ規則: 台帳チャンク対 {len(policy.allowed_chunk_pairs)} 組 / "
          f"別名台帳 {len(policy.doc_aliases)} 文書 / "
          f"異文書対を作れるチャンク {len(policy.cross_capable_chunk_ids)} 箇所")

    embeddings = compute_embeddings(chunks)
    sampler = AnchorSampler(chunks, embeddings)

    out_dir.mkdir(parents=True, exist_ok=True)
    # 秒まで含める + 既存があれば連番。分単位だと同じ分に2回流したとき
    # 先行バッチを無言で全消ししていた ("w" は truncate)。
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = out_dir / f"batch_{stamp}.jsonl"
    seq = 1
    while out_path.exists():
        out_path = out_dir / f"batch_{stamp}_{seq}.jsonl"
        seq += 1

    caller = llm or llm_generate

    # 異文書跨ぎが必須の素材キーは戦略表 (requires_multi_doc) から導く。手書きの集合を
    # 繰り返しの内側に置くと、多文書戦略を足したときに早期棄却をすり抜ける。
    multi_doc_required = _sampling.multi_doc_required_aspects()
    # 早期棄却の層別内訳 (素材キー × 理由)。捨てた件数を出さないと、供給が痩せた原因が
    # 位置差の閾値なのか素材不良なのかを事後に切り分けられない。
    early_skips: dict[tuple[str, str], int] = {}

    written = 0
    with out_path.open("w", encoding="utf-8") as f:
        for i in range(n):
            spec = _build_spec(rng)
            sampler_key = spec["aspect"]
            anchors = sampler.select(sampler_key, rng)
            if anchors is None:
                # コーパスがこの観点の組成 (複数チャンク/複数文書) を作れない → skip
                print(f"[generate] skip ({sampler_key}): コーパスが必要なチャンク組成を作れず")
                _bump(early_skips, sampler_key, "コーパスが組成を作れず")
                continue
            if sampler_key in multi_doc_required:
                reason = early_skip_reason(sampler_key, anchors)
                if reason:
                    anchor_docs = sorted({c.doc_id for c in anchors})
                    print(
                        f"[generate] skip ({sampler_key}): anchor が単一 doc に縮退 "
                        f"(docs={anchor_docs}, {reason}) — 異 doc 跨ぎも遠隔参照も作れず"
                    )
                    _bump(early_skips, sampler_key, reason)
                    continue
            few_shot = _sample_seeds(seeds_path, rng, k=3)
            prompt = _render_generate_prompt(body, anchors, spec, few_shot)
            try:
                # max_tokens は 4096 に明示。
                # Gemma 4 26B-A4B (ctx=16384) に対し prompt 入力が ~8000 token 近くに
                # 達することがあり、既定 8192 だと合計 16384 を超えて 400 で落ちる事例があった。
                # QA 1問の JSON 出力は実測で 1500-2500 token なので 4096 で十分マージンあり。
                # force_json=True で JSON mode 有効化 → 文字列途中切断や fence 外
                # コメント等の "もっともらしいが壊れたJSON" を抑制
                raw = caller(
                    prompt=prompt, model=model, response_model=None,
                    force_json=True, max_tokens=4096,
                )
                data = _coerce_to_dict(raw)
                # v2.1: connection (接続の一文) はスキーマ外の足場。取り出して
                # difficulty_rationale に残す (レビューUIで見える)。
                connection = str(data.pop("connection", "") or "").strip()
                data["qa_id"] = _stable_qa_id(data.get("question", ""), anchors, spec["aspect"])
                data["generation"] = GenerationInfo(
                    model=model,
                    prompt_version=prompt_version,
                    generated_at=datetime.now(),
                ).model_dump(mode="json")
                qa = QAItem.model_validate(data)
                # 生成LLM は doc_id 欄に chunk_id (foo__c0012) を書くことがある。
                # 保存前に正規化して chunk_id は本来の欄へ移す。歪んだまま保存すると
                # 下流の doc 単位集計 (跨ぎ判定・multi_doc ラベル) が軒並み誤る。
                normalize_rationale_ids(qa)
                if connection:
                    qa.difficulty_rationale = (
                        f"接続根拠: {connection} / " + qa.difficulty_rationale
                    ).strip(" /")
                # 検索難易度は LLM の自己申告を使わず、チャンク組成から決定論的に確定。
                qa.retrieval_level = score_retrieval_level(anchors)
                qa.retrieval_difficulty = compute_retrieval_difficulty(anchors)
                # answer_level は LLM の暫定値のまま。filter の判定LLMが実態で上書き確定する。
            except (LLMError, ValidationError, json.JSONDecodeError) as e:
                # For Pydantic ValidationError the first line is generic
                # ("N validation errors for QAItem"); the next 1-2 lines have
                # the actual field + reason — keep those for diagnosability.
                lines = str(e).splitlines()
                detail = " | ".join(line.strip() for line in lines[1:4] if line.strip())[:300]
                print(f"[generate] skip ({type(e).__name__}): {lines[0]} :: {detail}")
                continue

            # Post-gen sanity check: katakana neologisms in question/answer
            # that don't appear in any anchor chunk → LLM fabricated jargon.
            fabricated = detect_fabricated_terms(
                qa.question + " " + qa.answer, anchors
            )
            if fabricated:
                print(f"[generate] skip {qa.qa_id} (fabricated terms): {fabricated}")
                continue

            # Post-gen sanity check: 多 doc アンカーを渡したのに rationale が 1 doc しか
            # 持たないと、多文書の観点の本質である異 doc 横断が成立しない。
            # sampling 側は 2 doc 渡すよう指定済みなのに Gemma が 1 doc に縮める事例があった
            # (v1.7 smoke では 18件中 全件が rationale 単一 doc に縮退)。
            mismatch = detect_single_doc_rationale_with_multi_anchor(qa, anchors)
            if mismatch:
                anchor_docs, rat_docs = mismatch
                print(
                    f"[generate] skip {qa.qa_id} (rationale 単一doc): "
                    f"anchors={sorted(anchor_docs)} rationale={sorted(rat_docs)}"
                )
                continue

            # Post-gen sanity check: 場所当て (条文の所在だけ尋ねる) は RAG 評価に
            # 値しない。「どの条文」「第何条」等の場所探索表現を検出して落とす。
            place_findings = detect_place_finding_question(qa.question)
            if place_findings:
                print(
                    f"[generate] skip {qa.qa_id} (場所当て): "
                    f"phrases={place_findings} :: {qa.question[:80]}"
                )
                continue

            # Post-gen sanity check: 質問文に条文番号が 3 個以上列挙されているのは
            # 「実務者が聞かない」型 (答えのヒントを質問側に書き込んでいる)。
            article_count = detect_article_enumeration(qa.question)
            if article_count >= 3:
                print(
                    f"[generate] skip {qa.qa_id} (条文番号列挙 {article_count}個): "
                    f"{qa.question[:90]}"
                )
                continue

            # Post-gen sanity check: 「Xの経験者がYに従事する場合」のような
            # 経歴ピボット (無関係チャンク2題を架空経歴で強引に接続) を検出。
            pivot = detect_career_pivot(qa.question)
            if pivot:
                print(
                    f"[generate] skip {qa.qa_id} (経歴ピボット): "
                    f"phrases={pivot} :: {qa.question[:90]}"
                )
                continue

            # Post-gen sanity check: 「第N条に関連する事項を確認したい。第N条に
            # 関連する様式は」のような既知前提引用 (場所当ての変種) を検出。
            premise = detect_known_premise_quote(qa.question)
            if premise:
                print(
                    f"[generate] skip {qa.qa_id} (既知前提引用): "
                    f"phrases={premise} :: {qa.question[:90]}"
                )
                continue

            # Post-gen sanity check: rationale.text が条文番号断片だけのものを
            # 含む場合、多 doc 跨ぎを偽装した実質単 doc 問題なので skip。
            fragments = detect_fragment_rationale(qa)
            if fragments:
                snippets = " | ".join(f"#{i}:{t[:20]}" for i, t in fragments)
                print(
                    f"[generate] skip {qa.qa_id} (断片rationale): {snippets}"
                )
                continue

            # v2.0 追加: rationale.text の文字数が下限 30 未満は水増し疑い。
            short = detect_short_rationale(qa, min_chars=30)
            if short:
                snippets = " | ".join(f"#{i}({n}字):{t[:20]}" for i, n, t in short)
                print(
                    f"[generate] skip {qa.qa_id} (rationale 字数不足): {snippets}"
                )
                continue

            # v2.0 追加: answer 中の固有値 (様式番号/条文/数値+単位 等) が
            # rationale.text に 1 件も逐語存在しないなら、捏造 or 裏取り不足。
            ungrounded = detect_ungrounded_answer_tokens(qa)
            if ungrounded:
                print(
                    f"[generate] skip {qa.qa_id} (固有値 裏取り無し): "
                    f"tokens={ungrounded}"
                )
                continue

            f.write(qa.model_dump_json() + "\n")
            written += 1
            # 全チェックを通過したので、このアンカー組を使用済みとして確定する
            sampler.commit(anchors)
            if len(anchors) > 1:
                doc_ids = "+".join(sorted({c.doc_id for c in anchors}))
                print(f"[generate] {qa.qa_id} {spec['aspect']} anchors={len(anchors)} docs={doc_ids}")

    print(f"[generate] wrote {written}/{n} QAs to {out_path}")
    if early_skips:
        total = sum(early_skips.values())
        print(f"[generate] 素材段階で捨てた {total} 件の内訳 (素材キー / 理由 — "
              f"位置差の閾値は {gap}):")
        for (key, reason), cnt in sorted(early_skips.items(), key=lambda kv: -kv[1]):
            print(f"  {key} / {reason}: {cnt}")
    if sampler.compat_misses:
        print("[generate] aspect compatibility misses (fell back to full pool):")
        for asp, cnt in sorted(sampler.compat_misses.items(), key=lambda kv: -kv[1]):
            print(f"  {asp}: {cnt} (no chunk matched compatibility predicate)")
    if sampler.difficulty_misses:
        print("[generate] difficulty misses (コーパスが組成を作れず skip):")
        for asp, cnt in sorted(sampler.difficulty_misses.items(), key=lambda kv: -kv[1]):
            print(f"  {asp}: {cnt} (multi-chunk 組成を作れなかった)")
    if sampler.diversity_rejects:
        print(f"[generate] 分散制約による再抽選: {sampler.diversity_rejects} 回 "
              f"(使用済みチャンク組・文書対上限 {AnchorSampler.MAX_PER_DOC_PAIR})")
    return out_path


# 4+ chars of katakana / extended phrases — LLM 造語の典型形式
_KATAKANA_PHRASE_RE = re.compile(r"[ァ-ヴー・]{4,}")


# v2.0 追加: answer 中の固有値を抽出する正規表現群。
# answer に登場する「答えそのもの」になる文字列で、これらは必ずいずれかの
# rationale.text に逐語で出てこなければならない (= 固有値の逐語裏取り)。
_ANSWER_TOKEN_PATTERNS = [
    r"様式第[０-９0-9一二三四五六七八九十百千]+号?",
    r"別表第[０-９0-9一二三四五六七八九十百千]+",
    r"附属書[A-ZＡ-Ｚ]",
    r"JIS\s*[A-Z]\s*\d{3,5}(?:[-－]\d+)?",
    r"ISO\s*\d{3,5}",
    r"ASME\s*[A-Z]+(?:\.\d+)?",
    r"\d+(?:\.\d+)?\s*(?:MPa|kPa|mm|cm|m|kg|t|℃|倍|時間|分|秒|日|年|kW|MW|A|V|Hz)",
    r"第[０-９0-9一二三四五六七八九十百千]+条(?:第[０-９0-9]+項)?(?:第[０-９0-9]+号)?",
]
_ANSWER_TOKEN_RE = re.compile("|".join(_ANSWER_TOKEN_PATTERNS))
_WS_RE = re.compile(r"\s+")


def _normalize_for_match(s: str) -> str:
    """空白を除去し全角数字を半角に揃える (逐語照合の前処理)。"""
    half = s.translate(str.maketrans("０１２３４５６７８９", "0123456789"))
    return _WS_RE.sub("", half)


def detect_ungrounded_answer_tokens(qa: QAItem) -> list[str]:
    """answer 中の固有値で、どの rationale.text にも逐語存在しないものを返す。

    answer に「様式第6号」「20MPa」「第59条」のような具体値が出てくるのに、
    その文字列が rationale.text のどれにも逐語で含まれないなら、その固有値は
    LLM が捏造したか rationale の引用が不十分。skip 対象。
    """
    answer_norm_tokens = list(dict.fromkeys(_ANSWER_TOKEN_RE.findall(qa.answer)))
    if not answer_norm_tokens:
        return []
    rationale_blob = _normalize_for_match("".join(r.text for r in qa.rationale))
    missing: list[str] = []
    for tok in answer_norm_tokens:
        if _normalize_for_match(tok) not in rationale_blob:
            missing.append(tok)
    return missing


def detect_short_rationale(qa: QAItem, min_chars: int = 30) -> list[tuple[int, int, str]]:
    """rationale.text の文字数が下限未満のエントリを (index, len, text) で返す。

    9字や 13字の条文番号断片で rationale 配列を水増しする型を機械的に弾く。
    detect_fragment_rationale が正規表現で「番号だけ」を検出するのに対し、
    こちらは内容問わず長さだけで切る。両方併用が安全。
    """
    bad: list[tuple[int, int, str]] = []
    for i, r in enumerate(qa.rationale):
        n = len(r.text.strip())
        if n < min_chars:
            bad.append((i, n, r.text))
    return bad


def detect_single_doc_rationale_with_multi_anchor(
    qa: QAItem, anchors: list[Chunk],
) -> Optional[tuple[set[str], set[str]]]:
    """anchor が 2 doc 以上なのに rationale が 1 doc しか持たない場合、(anchor_docs, rationale_docs) を返す。
    違反でなければ None。

    multi_hop / multi_doc_reference 等の「異 doc 跨ぎ」を意図して
    sampling が 2 doc 渡したのに、生成 LLM が「1 doc で書ける」と判断して片方を
    捨てているケースを検出する。
    """
    anchor_doc_ids = {c.doc_id for c in anchors}
    if len(anchor_doc_ids) < 2:
        return None  # 元から単一 doc なら検査対象外
    rationale_doc_ids = {r.doc_id for r in qa.rationale}
    if len(rationale_doc_ids) >= 2:
        return None  # rationale も 2 doc 以上なら OK
    return anchor_doc_ids, rationale_doc_ids


# v1.9 追加: 断片 rationale 検出。
# 「第N条」「第N条第M項」のような条文番号断片だけを rationale.text に置き、
# 実体は別 doc に閉じる cross-doc 偽装を弾く。
_FRAGMENT_RATIONALE_RE = re.compile(
    r"^\s*(?:第\d+(?:条|項|号)(?:[（(][^）)]{0,8}[）)])?[\s、,]*)+\s*$"
)


def detect_fragment_rationale(qa: QAItem) -> list[tuple[int, str]]:
    """rationale.text が条文番号や箇条見出し断片だけの実体不足エントリを返す。

    多 doc 跨ぎを偽装するために「第１０７条」「第１項」「（ロ）第１０７条第１項の試験」
    といった番号断片を rationale に貼り付ける型を機械的に検出する。
    返り値は (index, text) のリスト。空なら違反なし。
    """
    bad: list[tuple[int, str]] = []
    for i, r in enumerate(qa.rationale):
        text = r.text.strip()
        if not text:
            bad.append((i, text))
            continue
        # 全角数字を半角に正規化してマッチさせる
        norm = text.translate(str.maketrans("０１２３456789", "0123456789"))
        # 数字の半角化を完全にする
        norm = norm.translate(
            str.maketrans({"０":"0","１":"1","２":"2","３":"3","４":"4","５":"5","６":"6","７":"7","８":"8","９":"9"})
        )
        # 番号断片のみ
        if _FRAGMENT_RATIONALE_RE.match(norm):
            bad.append((i, text))
            continue
        # 極端に短い rationale (10文字未満) も実体不足とみなす
        if len(text) < 10:
            bad.append((i, text))
    return bad


# 場所当て (条文・章節の所在を問うだけ) の検出パターン。
# 「どこに」+ 「定め/規定/書か」 や、「どの条文」「第何条」を主に拾う。
# 「どの規定」「どの試験」「どの基準」は内容を問う文脈で正当に使われるので除外。
_PLACE_FINDING_PATTERNS = [
    r"どの条文",
    r"どの条",
    r"どこに定め",
    r"どこに規定",
    r"どこに書か",
    r"第何条",
    r"第何章",
    r"第何節",
    r"どの章に書",
    r"どの章で",
    r"何条で規定",
    r"何条に定め",
]
_PLACE_FINDING_RE = re.compile("|".join(_PLACE_FINDING_PATTERNS))


_ARTICLE_NUMBER_RE = re.compile(r"第\d+条")


def detect_article_enumeration(question: str) -> int:
    """質問文に含まれる条文番号 (「第N条」) の異なり数を返す。

    実務者は答え合わせ用に条文番号を覚えていないので、質問文に複数の
    条文番号が列挙されているのは「答えのヒントを質問側に書き込んだ」
    試験文体の徴候。3 個以上で skip 対象。
    """
    matches = _ARTICLE_NUMBER_RE.findall(question)
    return len(set(matches))


# 経歴ピボット (無関係な経歴で 2 題を強引に接続) の検出。
# 「Xの経験/従事者が Yに関わる/従事する/設計する場合」のような構文を捉える。
_CAREER_PIVOT_PATTERNS = [
    r"経験[ががのを]\S{0,8}従事",
    r"経験[ががのを]\S{0,8}関わる",
    r"経験[ががのを]\S{0,8}行う",
    r"経験[ががのを]\S{0,8}設計",
    r"従事[ ]?した?経験",
    r"携わ\S{0,4}者が",
    r"従事[ ]?する者が\S{0,8}関わ",
    r"設計\S{0,4}従事[ ]?した?経験",
]
_CAREER_PIVOT_RE = re.compile("|".join(_CAREER_PIVOT_PATTERNS))


# 既知前提引用: 質問者が「第N条が答えに関係する」と既に知っているように書く形。
# 「第N条に関連する事項を確認したい。第N条に関連する様式は」のような
# 同一条文の重複言及や、答えに使う先を質問側で指定する型を捉える。
_KNOWN_PREMISE_PATTERNS = [
    r"第\d+条に関連する事項",
    r"第\d+条に関連する[^。]{0,12}様式",
    r"第\d+条に関連する[^。]{0,12}記録",
    r"第\d+条に基づき[^。]{0,20}様式",
    r"第\d+条に基づく[^。]{0,12}様式",
    r"第\d+条に紐づ[^。]{0,12}様式",
    r"第\d+条に関する事項を確認",
    r"第\d+条の規定に基づき[^。]{0,12}様式は",
    # v1.9 追加 (audit で見つかった隠れ変種)
    r"第\d+条第\d+項の規定に準じて",       # 「第59条第3項の規定に準じて補強」
    r"第\d+条の規定に準じて",                # 「第14条の規定に準じて補強」
    r"第\d+条に基づいて",                    # 「第6条第5項の規定に基づいて」
    r"第\d+条第\d+項の規定に基づいて",
    r"第\d+条になった際",                    # 「第N条になった際」
    r"[（(]第\d+条[）)]",                    # 質問文中の括弧書き条文番号 (第77条) 系
    r"[（(]第\d+条第\d+項[）)]",
    r"第\d+条に関連して使用",                # 「第77条に関連して使用すべき様式」
]
_KNOWN_PREMISE_RE = re.compile("|".join(_KNOWN_PREMISE_PATTERNS))


def detect_known_premise_quote(question: str) -> list[str]:
    """質問文に「第N条が答えに関係する」と質問者が既に知っている前提のパターンを検出。

    実務者は条文番号を覚えていない前提なので、「第N条に関連する〜を確認したい」型は
    場所当ての変種 (= 既知前提引用) として弾く。
    """
    return list(dict.fromkeys(_KNOWN_PREMISE_RE.findall(question)))


def detect_career_pivot(question: str) -> list[str]:
    """質問文に「Xの経験者がYに関わる場合」型のピボット構文があれば返す。

    sampling が無関係ドメインの 2 doc をペアにしたとき、Gemma が両 doc
    を rationale に引くために「Xの経験者がYに従事する場合」のような
    架空経歴で強引に接続する不良型を量産する。これを後段で機械的に弾く。
    """
    return list(dict.fromkeys(_CAREER_PIVOT_RE.findall(question)))


def detect_place_finding_question(question: str) -> list[str]:
    """質問文に「条文の所在だけを問う」表現が含まれるなら、その表現を返す。

    「どの条文の規定に適合すればよいか」「第何条か」のような場所当ては、
    RAG の評価では内容理解を測れないので落としたい。
    一方「どの試験」「どの基準」「どの規定 (内容)」のような中身を問う表現は
    場所当てではないので、ここでは弾かない。
    """
    return list(dict.fromkeys(_PLACE_FINDING_RE.findall(question)))


def detect_fabricated_terms(qa_text: str, anchor_chunks: list[Chunk]) -> list[str]:
    """Return katakana neologisms in qa_text that don't appear in any anchor.

    These are typically LLM-fabricated jargon (e.g. ディスミッション・エクスクルージョン).
    Common loanwords (4+ chars katakana) get caught, so this is conservative.
    """
    blob = "".join(c.text for c in anchor_chunks)
    found: list[str] = []
    for m in _KATAKANA_PHRASE_RE.finditer(qa_text):
        phrase = m.group(0)
        if phrase not in blob and phrase not in found:
            found.append(phrase)
    return found


def _coerce_to_dict(raw: Any) -> dict:
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str):
        from .llm import _parse_json

        parsed = _parse_json(raw)
        if not isinstance(parsed, dict):
            raise LLMError(f"Expected JSON object, got {type(parsed).__name__}")
        return parsed
    raise LLMError(f"Unsupported LLM output type: {type(raw).__name__}")
