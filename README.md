# rageval-rag

社内ドキュメントから **RAG 評価用 QA データセット** (検索から回答までを評価する問い) を半自動で構築する CLI ツールキット。
チャンク化 → 生成 → 判定で絞り込み → (任意の根拠の点検・検索付きの実走検証) → 人手レビュー → 可視化、を
1コマンドずつ実行できる。生成から実走検証までを1本で流す `pipeline` もある。

> **用途の区別**: 本ツールは RAG の検索から回答までの評価セットを作る。検索だけの評価セットは別のプログラム
> (embedding-trainer の datagen)、ナレッジグラフ用の評価セット (グラフの経路が要る問い) は rageval-kg で作成する。

設計の根拠は [RAG評価データセット作成手順書.md](RAG評価データセット作成手順書.md) (Fujitsu RAG Hard Benchmark の4軸診断と
neoAI J-RAGBench の5カテゴリを統合した手順) と、実装方針の [rag_eval_dataset_plan.md](rag_eval_dataset_plan.md) /
[rag_eval_dataset_r1_plan.md](rag_eval_dataset_r1_plan.md) (R1 = 25観点 × 5カテゴリの3階層モデル) を参照。

---

## 問いの軸

| 階層 | 中身 | 定義場所 |
|---|---|---|
| ① 能力評価軸 | **5カテゴリ × 25観点** (`category[]` / `aspect[]`)。生成のたびに25観点から1つを抽選する | [aspects.py](src/rageval_rag/aspects.py) |
| ② 診断軸 | 4軸の真偽タグ: 推論複雑度 / 検索難易度 / 資料構造 / 説明可能性 (根拠の厳密さ) | [schema.py](src/rageval_rag/schema.py) |
| ③ 難易度 | 検索難易度・回答難易度の Easy / Medium / Hard と、その根拠文 | 同上 |

検索難易度はチャンク組成から決定論的に付け、`rag-verify` の実測で上書きする。回答難易度は判定LLM (`filter`) が実態で確定する。

---

## 全体像

```
data/docs/         (元文書 .txt/.md/.pdf)
  │  ① chunk
  ▼
data/chunks/       (チャンク JSONL, 1 doc = 1 ファイル)
  │  ② generate                (25観点から1問ずつ観点を抽選して作問)
  ▼
data/raw/          (生成直後 QA JSONL, batch_YYYYMMDD_HHMMSS.jsonl)
  │  ③ filter                  (判定LLM + 重複検知 + 引用の逐語照合)
  ▼
data/filtered/     (合格 QA)
  │  ③' answer-grounding       (任意。根拠を1つずつ伏せて、全根拠が答えに要るかを測る)
  │  ④  rag-verify             (任意。vector RAG が解けるかを ground truth として測る)
  │  ⑤  review / stats / web
  ▼
data/reviewed/     (人手 accept/edit/reject 済, コミット対象)
```

各段は同名のファイルに書き出すので、再実行で上書きされる。`stats` / `web` はどの段の JSONL に対しても可視化できる。

`pipeline` は ②〜④ (generate → filter → 根拠チャンクの特定 → answer-grounding → rag-verify) を1コマンドで流す。
成果物は原石 (`<batch>.jsonl`) と全部入り (`<batch>.filtered.jsonl`) の2つだけで、filter 以降はすべて全部入りファイルへ上書きで追記する (後述)。

---

## セットアップ

```bash
uv lock          # 初回のみ。uv.lock は依存 (neo4j) を外す前のままなので更新が要る
uv sync --extra dev
cp .env.example .env  # 後述の環境変数を埋める
```

Python 3.12+ / `uv` 0.8+。

### 環境変数 (`.env`)

方針はオンプレ完結・費用最小。生成も判定もオンプレの推論サーバを既定にし、Azure は判定の最後の逃げ道としてだけ残す。

| 用途 | 変数 | 既定値 / 例 |
|---|---|---|
| 生成LLM (vLLM, OpenAI互換) | `VLLM_ENDPOINT` (もしくは `VLLM_BASE_URL`) | `http://localhost:8000/v1` |
| 〃 | `VLLM_MODEL` | 未設定なら `google/gemma-4-26B-A4B-it` (generate / discover-patterns / rag-verify の回答役。Azure へは落ちない) |
| 〃 | `VLLM_API_KEY` | `dummy` (vLLM 既定で OK) |
| 〃 | `VLLM_TIMEOUT` | `300` |
| 判定LLM (オンプレ, **最優先**) | `JUDGE_MODEL` | filter / answer-grounding / rag-verify の照合の既定 |
| 〃 | `VLLM_MODEL_ENDPOINTS` | JSON `{モデル名: base_url}`。生成と判定で別の vLLM サーバを使うときの振り分け表。未登録のモデルは `VLLM_ENDPOINT` へ |
| 提供元の固定 | `LLM_PROVIDER` | `vllm` にすると、クラウド (Azure / Anthropic) へ解決される呼び出しを発呼せずに止める |
| 埋め込み (多チャンク戦略 / 重複検知 / rag-verify) | `VLLM_EMBEDDING_ENDPOINT` | `http://localhost:8003/v1` |
| 〃 | `VLLM_EMBEDDING_MODEL` | `cl-nagoya/ruri-v3-310m` |
| リランカー (rag-verify の2段目) | `RERANK_ENDPOINT` / `RERANK_MODEL` | `http://localhost:8006/v1` / `cl-nagoya/ruri-v3-reranker-310m`。両方あれば検索方式が `hybrid_rerank` になる |
| 判定LLM (Azure OpenAI, 最後の逃げ道) | `AZURE_OPENAI_ENDPOINT` / `AZURE_OPENAI_API_KEY` / `AZURE_OPENAI_API_VERSION` | — |
| 〃 | `AZURE_OPENAI_CHAT_DEPLOYMENT_NAME` | `JUDGE_MODEL` が無いときだけ判定の既定になる |
| 判定LLM (Claude) | `ANTHROPIC_API_KEY` | — |
| PDF 抽出 (Azure DI) | `AZURE_DI_ENDPOINT` / `AZURE_DI_API_KEY` / `AZURE_DI_MODEL` | `prebuilt-layout` |

既定のモデルは [cli.py](src/rageval_rag/cli.py) の2つの関数だけで決まる:

- 判定 (`_judge_default`): `JUDGE_MODEL` → `AZURE_OPENAI_CHAT_DEPLOYMENT_NAME` → コマンドごとの既定名
  (`gpt-4.1-mini`、answer-grounding だけ `gpt-4.1`)。Azure は `JUDGE_MODEL` が無いときの最後の逃げ道。
- 生成 (`_generator_default`): `VLLM_MODEL` → `google/gemma-4-26B-A4B-it`。件数が多いので、設定漏れで黙ってクラウドへ出ないよう Azure へは落とさない。

どちらも `--model` / `--judge-model` 等を明示すればそちらが勝つ。

モデル名で接続先を自動判定する ([llm.py](src/rageval_rag/llm.py) の `_resolve_backend`。`LLM_PROVIDER` があればそれが最優先):

- `claude*` / `anthropic/*` → Anthropic
- `AZURE_OPENAI_CHAT_DEPLOYMENT_NAME` と一致、または `azure/*` → Azure OpenAI
- それ以外 → vLLM (OpenAI 互換。`VLLM_MODEL_ENDPOINTS` に載っていればその接続先)

---

## コマンド対応表

| コマンド | 役割 |
|---|---|
| `chunk` | 文書をチャンクに分割 |
| `discover-patterns` | コーパス固有の参照識別子を LLM に発見させる (任意) |
| `generate` | 25観点から1問ずつ観点を抽選し、観点に合ったチャンクを選んで QA を生成 |
| `pipeline` | generate → filter → 根拠チャンクの特定 → answer-grounding → rag-verify を1本で流す。未判定が残れば工程の切れ目で止める |
| `filter` | 判定LLMで6軸スコアリング + 重複検知 + 根拠検証。`--reject-too-easy` / `--require-rag-fail` / `--require-rag-hit` / `--require-rationale-retrieved` で rag-verify 結果や難易度を使った絞り込みも可能 |
| `answer-grounding` | 根拠を1つずつ伏せて (leave-one-out) 答えが決まるかを判定LLMで測り `answer_grounding` を付与。`--sync-difficulty` で検索難易度の multi_doc / multi_chunk を根拠の実態に合わせ直す |
| `rag-verify` | 検索付きで vector RAG が解けるかを ground truth として測り `rag_verification` を付与。実測から検索難易度を上書きする |
| `review` | レビューUI (Streamlit) |
| `stats` | ダッシュボード + レビュー統合 (Streamlit, 3タブ: レビュー / 一覧 / 分析)。データセットは画面上で切替 |
| `web` | **React 版 Web UI** (Streamlit 版と同じ3タブ構成・同じ保存先)。ビルド済みの画面は分割前の版 (後述) |

---

## チャンク化と参照識別子

### `chunk` — 文書をチャンクに分割

```bash
uv run rageval-rag chunk --docs data/docs --out data/chunks
# オプション:
#   --chunk-size 800 --chunk-overlap 100
#   --pdf-backend auto|pypdf|azure_di   (auto は AZURE_DI_* があれば azure_di)
```

[chunker.py](src/rageval_rag/chunker.py) の振る舞い:

- 拡張子: `.txt` / `.md` / `.pdf`
- `.md` は見出し階層 (`#`〜`######`) を辿って各チャンクの `section_path` に格納
- `.pdf` (pypdf) はページ単位で抽出して再帰分割、`page` を保持
- `.pdf` (Azure DI) は `prebuilt-layout` の Markdown を経由してページ番号+見出しを両取り
  - Azure DI の結果は `<file>.pdf.di.md` にキャッシュされ、PDF より新しければ再呼び出ししない
- 全形式で「参照識別子」を正規表現で抽出 → `references` に格納
  (JIS/ISO/IEC/ASME、`第N章`、`第N節`、`第N条`、`第N項`、`別表N`、`附属書X`、`N.N.N項` 等)

### `discover-patterns` — 参照識別子の追加発見 (任意, 1回だけ)

社内文書 ID や独自の章節記法など、組み込みの正規表現では拾えない参照識別子を LLM に
列挙させる。発見したパターンは `data/chunks/_discovered_patterns.json` に保存され、
以降の `chunk` 実行で自動的に使われる。

```bash
uv run rageval-rag discover-patterns --chunks data/chunks
# 発見したパターンを実 references に反映したいときは:
uv run rageval-rag discover-patterns --chunks data/chunks --rechunk --docs data/docs
```

ガードレール ([chunker.py](src/rageval_rag/chunker.py) の `discover_patterns`):
- Python `re` でコンパイル可能か検査
- サンプル内で1件もマッチしないパターンは捨てる
- サンプルの5%以上を覆う貪欲パターン (例 `\d+`) も捨てる

---

## 生成: `generate`

```bash
uv run rageval-rag generate \
  --chunks data/chunks --out data/raw --n 50 \
  --model "$VLLM_MODEL"
```

毎ループで25観点から1つを抽選し、その観点に応じた **アンカーチャンク選択戦略**
([sampling.py](src/rageval_rag/sampling.py) の `ASPECT_STRATEGIES`) で1〜3個のチャンクを選んで生成プロンプト
([prompts/generate.md](prompts/generate.md)) に渡す:

| 戦略 | 適用観点 (内部値) |
|---|---|
| `MultiDocByEmbedding(n=3, sim_floor=0.5)` | `multi_source_integration` (複数情報源の統合) |
| `MultiDocByEmbedding(n=2, force_distinct_doc=True, sim_floor=0.5, require_article_overlap, exclude_list_chunks)` | `multi_doc_reference` (マルチドキュメント参照) |
| `SameDocRemote(n=2, min_position_gap=3)` | `remote_reference` (遠隔参照) |
| `ReferenceFollow(n=2)` | `standards_reference` (規格・規定番号参照) |
| `MultiDocByEmbedding(n=2, sim_floor=0.5, require_article_overlap, exclude_list_chunks)` | `multi_hop` (マルチホップ) |
| `SingleChunk` | 上記以外の20観点 |

- 各観点には「適合述語」が紐づいており ([sampling.py](src/rageval_rag/sampling.py) の `ASPECT_COMPATIBILITY`)、
  例えば `simple_table` には表マーカー (`|---`/`<table>`) を含むチャンクだけが渡される。
  適合チャンクが無い場合は警告を出して全プールにフォールバック。
- 異文書跨ぎが要る観点 (`multi_source_integration` / `multi_doc_reference` / `multi_hop`) で
  アンカーが単一文書に縮退した組は、生成の前に捨てる。捨てた件数は素材キー × 理由で最後にログへ出す。
- 観点ごとの作問ガイド (良い問い / 避ける型) は [prompts/aspect_examples.md](prompts/aspect_examples.md) から差し込む。
- 生成後の機械検品で次の問いを捨てる ([generate.py](src/rageval_rag/generate.py)): 元チャンクに無いカタカナ造語 /
  複数文書のアンカーなのに根拠が1文書 / 場所当て (「どの条文」「第何条」) / 質問に条番号を3個以上列挙 /
  経歴ピボット / 既知前提の引用 / 条番号だけの断片根拠 / 30字未満の根拠 / 回答の固有値 (様式番号・条番号・数値+単位) が根拠に逐語で無い。
- 検索難易度 (`retrieval_level` と `retrieval_difficulty`) は LLM の自己申告を使わず、アンカーの組成から決定論的に付ける
  (単一チャンク = Easy、同一文書の複数チャンク = Medium、複数文書または位置差10以上 = Hard)。

### 作問の入力台帳 (`data/seeds/`)

| 台帳 | 既定パス | 本リポジトリ | 無いとき |
|---|---|---|---|
| 作問例 (few-shot) | `data/seeds/seeds.json` (`--seeds`) | **含めていない** | 警告を出して作問例なしで作問する |
| 文書名の別名台帳 | `data/seeds/doc_aliases.json` (`--doc-aliases`) | 含む (プラント文書・合成文書の別名) | 明示参照 (文書名の名指し) による異文書対が成立しない |
| 異文書対の許可リスト | `data/seeds/anchor_pairs_manual_v1.jsonl` (`--anchor-pairs`) | 含めていない | 警告を出し、規格番号の共有と明示参照だけで異文書対を作る |
| 規格団体の接頭辞 | `data/seeds/standard_prefixes.json` | 含めていない | 既定の JIS / ISO / IEC / ASME / JPI / JEC / JEM / API / EN / NFPA を使う |

異文書のチャンク対は、規格番号の共有・明示参照・許可リストのいずれかで正当化される場合だけ組む
(別文書の同じ「第N条」を同一視しない)。`filter` の誤結合検出も同じ台帳を読む。

### 25観点の中身

[aspects.py](src/rageval_rag/aspects.py) より、内部値と日本語ラベル:

| カテゴリ | 観点 (内部値 → 日本語ラベル) |
|---|---|
| **統合 (Integration)** | `multi_source_integration` 複数情報源の統合 / `multi_doc_reference` マルチドキュメント参照 / `remote_reference` 遠隔参照 / `standards_reference` 規格・規定番号参照 |
| **推論 (Reasoning)** | `quantitative_calc` 数値計算 / `multi_hop` マルチホップ / `negation` 否定推論 / `causal` 因果推論 / `temporal` 時間推論 / `comparison_conditional` 比較・条件判断 |
| **論理 (Logic)** | `synonym_interpretation` 同義関係の解釈 / `numeric_inclusion` 数値包含関係 / `concept_inclusion` 概念包含関係 / `vocabulary_mismatch` 語彙ミスマッチ / `abstraction_gap` 抽象度の乖離 |
| **図表 (Figure)** | `simple_table` 単純表 / `complex_form` 複雑帳票 / `concept_diagram` 概念図・構成図 / `flowchart` フローチャート / `chart_graph` グラフ・チャート / `complex_layout` 複雑レイアウト / `large_enumeration` 大量列挙 |
| **棄権 (Abstention)** | `insufficient_evidence` 根拠不足 / `contradictory_evidence` 根拠の矛盾 / `fragmented_chunk` 不完全なチャンク区切り |

---

## 判定で絞り込み: `filter`

```bash
uv run rageval-rag filter \
  --in data/raw/batch_YYYYMMDD_HHMMSS.jsonl \
  --chunks data/chunks --out data/filtered
# --model の既定は JUDGE_MODEL (無ければ Azure 配備名)。claude-sonnet-4-6 等も指定可
```

判定軸 ([filter.py](src/rageval_rag/filter.py), [prompts/judge.md](prompts/judge.md)):

| 観点 | 種別 | 既定しきい値 |
|---|---|---|
| `answerability` | 1〜5 | `--answerability-min 4.0` |
| `grounding` | 1〜5 | `--grounding-min 4.0` |
| `leakage` | `pass`/`fail` | `--skip-leakage` で無効化可 |
| `difficulty_match` | `aligned`/`too_easy`/`too_hard` | 棄却条件には使わない (タグのみ)。判定LLMの実態で `answer_level` を確定する |
| `uniqueness` (埋め込みコサイン由来) | 0〜1 | `--uniqueness-max 0.92` 超で重複扱い |
| `rationale_grounded` (決定論) | 0〜1 | `--rationale-grounded-min 0.5` |

- `rationale_grounded` は判定LLMを使わず、QAItem の `rationale[].text` が**その根拠が名乗る文書の**チャンクに
  空白を無視してそのまま含まれているかで照合する ([evidence.py](src/rageval_rag/evidence.py) の `match_rationales`)。
  既定は 0.5 で、半数以上の根拠が逐語で見つかれば通す (1.0 = 全件逐語必須)。
- 引用が複数文書に跨り、質問・回答の文書ローカルな番号 (第N条・様式第N・別表第N) が両方の文書に別文脈で現れ、
  その文書対が台帳で正当化されない場合は、別文書の同番号の誤結合として落とす。
- 判定LLMが失敗した観点がある問いは「未判定」として落とす (合格扱いにしない)。
- `--skip-uniqueness` で埋め込み呼び出しを丸ごとスキップ。

## 根拠の点検: `answer-grounding` (任意)

```bash
uv run rageval-rag answer-grounding --in data/filtered/batch_YYYYMMDD_HHMMSS.jsonl [--sync-difficulty]
# --judge-model の既定は JUDGE_MODEL (無ければ Azure 配備名 → gpt-4.1)
# --out を省略すると --in と同じ場所に <名前>.grounded.jsonl を書く
```

根拠を1つずつ伏せて (leave-one-out)、残りの根拠だけで答えの固有値が決まるかを判定LLMが根拠単位ごとに返す
([answer_grounding.py](src/rageval_rag/answer_grounding.py), [prompts/answer_grounding.md](prompts/answer_grounding.md))。

- 判定単位は `rationale.chunk_id` があればチャンク、無ければ文書。`pipeline` は点検の前に根拠チャンクを特定して
  `chunk_id` を埋める ([enrich.py](src/rageval_rag/enrich.py))。一文書のコーパスでも同じ文書の別チャンクを別の根拠として扱える。
- 結果は `qa.answer_grounding` に残る。どの根拠を伏せても答えが決まらないとき「全根拠必須」。
- 判定できなかった単位は `errors` に入り、全根拠必須とは認めない (障害を「その根拠は必須」に倒さない)。
- `--sync-difficulty` を付けると、検索難易度の `multi_doc` / `multi_chunk` を根拠の実態から計算し直す (`pipeline` は常に有効)。

---

## 検索付きの実走検証: `rag-verify` (任意)

生成→判定の LLM 自己ループから外れた信号を1本入れるための段。
「この QA は素の vector RAG でも解けてしまうのか」を実走で確かめ、結果を `qa.rag_verification`
として埋め込んでおく。難易度タグの妥当性チェックと、検索付きで解けない問いの抽出に使う。

[rag_verify.py](src/rageval_rag/rag_verify.py) の流れ:

1. 質問を検索する。既定は本番の RAG と同じ2段構成: 密ベクトル (Ruri, `VLLM_EMBEDDING_MODEL`) + BM25 の RRF 融合で候補プール (100件) を取り、
   `RERANK_ENDPOINT` / `RERANK_MODEL` があれば交差エンコーダで並べ直して上位 k を選ぶ (`hybrid_rerank`)。リランカーが無ければ `hybrid`
2. 上位 k チャンクだけを根拠に RAG モデル (`--rag-model`、既定 `VLLM_MODEL`) が回答
3. 「回答不能」「不明」「該当なし」等の言い回しは無回答扱いに正規化 ([rag_verify.py の `_is_unable_answer`](src/rageval_rag/rag_verify.py))
4. 判定LLM (`--judge-model`、既定 `JUDGE_MODEL`) が ground truth と候補回答を照合し `match` / `partial` / `no_match` を返す。
   照合できなかったときは `judge_ok=false` (「解けなかった」とは区別する)
5. **検索命中は2粒度で記録**: 根拠と同じ doc_id のチャンクが上位に居れば `retrieval_hit_doc=true`、全根拠について根拠本文を逐語で含むチャンクが上位に居れば `retrieval_hit_chunk=true` (本命指標)
6. `--update-labels` (既定) なら、実測から `retrieval_level` を上書きする (全根拠命中 = Easy / 一部命中か文書だけ命中 = Medium / 文書にも届かない = Hard)。履歴は `difficulty_rationale` に残る
7. 一時ファイルへ書き切ってから置き換えるので、長時間バッチが Ctrl-C / API 全断で途中で死んでも元のファイルは壊れない

```bash
uv run rageval-rag rag-verify \
  --in data/filtered/batch_YYYYMMDD_HHMMSS.jsonl \
  --chunks data/chunks
# --top-k の既定は 10 (本番の fetch→rerank→top10 に合わせた)
# --rag-model の既定は VLLM_MODEL、--judge-model の既定は JUDGE_MODEL (無ければ Azure 配備名)
# --out を省略すると --in を上書き
```

書き込まれる `qa.rag_verification` ([schema.py](src/rageval_rag/schema.py) `RAGVerification`):

| フィールド | 中身 |
|---|---|
| `top_k` | 検索で見た上位件数 |
| `retrieved_chunk_ids` | 実際に渡したチャンクID列 (順位保持) |
| `retrieval_mode` | 検索方式。`dense` (旧、記録の無い旧データもこれとして読む) / `hybrid` / `hybrid_rerank` |
| `retrieval_hit_doc` | 根拠と同じ doc_id のチャンクが上位 k に1個でも入ったか (bool) |
| `retrieval_hit_chunk` | **全ての根拠**について、根拠本文を逐語で含むチャンクが上位 k に入ったか。**検索健全性を見る本命指標** |
| `retrieval_hit_ratio` | 逐語一致した根拠の割合 (部分命中を捨てずに持つ)。1.0 = `retrieval_hit_chunk` |
| `retrieval_hit` | 旧フィールド。既存 JSONL との互換のため残置 (文書一致かチャンク一致のどちらかが真なら真) |
| `rag_answer` | RAG モデルが top-k から書いた回答文 (回答不能や API 失敗時は空文字) |
| `answer_match` | 判定LLMの照合結果。`match` / `partial` / `no_match` |
| `judge_raw` | 判定LLMが返した生の verdict 文字列。想定外応答 (例: `matched`) のときの事後検証用 |
| `judge_ok` | 判定LLMが正常に判定を返したか。false は「照合できなかった」で、障害由来の no_match を「RAG で解けない問い」に数えないための旗 |
| `rag_model` / `judge_model` / `verified_at` | 実行時メタ |

> **2粒度の使い分け**: 1文書が50チャンクを超えるコーパス (プラント技報など) では、根拠と無関係な章のチャンクが上位に入っただけで `retrieval_hit_doc` が真になり過大評価になる。本命の検索健全性は `retrieval_hit_chunk` を見る。

### `filter` で活用する (再フィルタ用フラグ)

`rag-verify` 実行後の JSONL をもう一度 `filter` にかければ、検証結果で絞り込める。
`rag_verification` が未付与の QA に対してこれらのフラグを指定したときは警告を出して条件を無視する
ので、未実行ファイルに当てて全件 drop する事故は起きない ([filter.py](src/rageval_rag/filter.py))。

| フラグ | 残す条件 | 主な使いどころ |
|---|---|---|
| `--require-rag-fail` | `answer_match == "no_match"` | vector RAG が解けない問いだけを残す (検索付きでも解けない難問の抽出) |
| `--require-rag-hit` | `answer_match == "match"` | vector RAG で解ける問いだけを残す (難易度タグの動作確認用) |
| `--require-rationale-retrieved` | `retrieval_hit_chunk == true` (旧データは `retrieval_hit` にフォールバック) | 根拠本文を逐語で含むチャンクが上位 k に入ったものだけ残す (検索健全性で切り出し) |
| `--reject-too-easy` | `difficulty_match != "too_easy"` | 判定LLMが「易しすぎる」と判定した QA を落とす (rag-verify 不要、難易度ベース) |

> `--require-rag-fail` と `--require-rag-hit` は相反する条件なので、同時指定すると CLI がエラーで早期に弾く。rag_verification がまだら (一部の QA だけに付いている) 状態では、未付与の件数を警告で出した上で「rag-verify 済みの QA だけ」に条件を適用する。

### 集計画面の「RAG検証」節

`stats` の「分析」タブには、rag-verify 済みのデータがあるときだけ **RAG検証** の節が出る ([stats_app.py の `_render_rag_verify_tab`](src/rageval_rag/stats_app.py))。表示内容:

- 健全性 KPI (検証済QA / 一致 / 部分一致 / RAG で解けない問い)
- 一致判定の分布 (緑=一致 / 黄=部分一致 / 赤=不一致) と検索命中の分布
- 観点別の判定割合 (不一致率の高い観点を上にソート)
- **RAG で解けない問いの一覧**: `判定LLMが答えあり (≥4) または未判定 + 不一致 + 照合成立` の QA を表で列挙。QA-ID / 観点 / 質問 / 正答 / RAGの回答 / 検索命中 / 答えやすさ の列を持つ

---

## 一括実行: `pipeline`

```bash
uv run rageval-rag pipeline \
  --chunks data/chunks --out data/run_v1 --n 25
# 既存の raw から始めるなら --in <raw.jsonl> (generate を飛ばす)
```

順に次の5工程を流す。

1. generate (原石 `<out>/<batch>.jsonl`)
2. filter (全部入り `<out>/<batch>.filtered.jsonl`。以降はこのファイルへ上書きで追記)
3. 根拠チャンクの特定 (決定論。`rationale.chunk_id` を埋める)
4. answer-grounding (`--sync-difficulty` 相当)
5. rag-verify (実測ラベル反映込み)

`--model` (既定 `VLLM_MODEL`) は生成・RAG 回答に、`--judge-model` (既定 `JUDGE_MODEL`) は filter / answer-grounding / rag-verify 照合にまとめて使う。

判定 (LLM) が失敗した QA はラベルを付けずに残し、工程の切れ目 (answer-grounding / rag-verify の後) で
未判定が残っていれば止める。障害のまま先へ進めると「未判定」が集計から漏れ、全件検証済みのように見えるため。
`--allow-partial` を付けると警告だけ出して最後まで流す。

---

## レビューと可視化

```bash
uv run rageval-rag review --in "data/filtered/batch_*.jsonl"
uv run rageval-rag stats  --in data/filtered   # ディレクトリ / 単一ファイル / glob どれもOK
```

`review` / `stats` のレビュー画面 ([review_app.py](src/rageval_rag/review_app.py) の `render_review_panel`):

- **上部ストリップ**: 進捗バー + 採用/修正/却下/未判定の集計 + 「未判定のみ表示」トグル + 「次の未判定へ」ボタン
- **左ナビ**: 全問(または未判定のみ)のリスト。⚪🟢🔵🔴 のマーク付き、クリックで移動
- **右本体**: ① 質問と回答 (修正モードでテキストエリア化)。分類・観点・難易度をチップで出す → ② 裏取り (アンカーチャンクを黄色ハイライト + rationale ごとの逐語一致 ✓✗) → ③ 減点式チェックリスト + 採用/修正/却下
- **折り畳み**: 難易度根拠 / 観点の定義 / 診断タグ / 判定LLMスコア / 生 JSON

減点式チェックリストの項目は [webapi/labels.py](src/rageval_rag/webapi/labels.py) の `CHECKLIST_GENERAL` が正本 (Streamlit 版と Web 版で共通)。

判定は即座に `data/reviewed/<データセット>/<元ファイル名>` へ保存され、次の問いへ進む
(保存先の決定は [webapi/service.py](src/rageval_rag/webapi/service.py) の `review_mirror_path` に一本化。
平たい旧配置 `data/reviewed/<元ファイル名>` は読み込みだけ後方互換で見る)。
`--in` は glob 可 (最新一致ファイルを開く)。`stats` の3タブ版では画面のサイドバーから
データセット・照合先チャンク・絞り込みを切り替えられる (照合先は「自動」で引用の一致する `data/chunks*` を選ぶ)。

`stats` の「分析」タブは、健全性チェック (件数・棄権比率・カテゴリ×検索難易度の未カバーセル・25観点の達成数・品質ゲート通過率) と
カテゴリ・検索難易度・回答難易度の分布を常時出し、カバレッジ (25観点) / 品質スコア / RAG検証を折りたたみ節で出す。
目標値と合格線は [webapi/labels.py](src/rageval_rag/webapi/labels.py) が正本 (合格線は filter の既定を引く)。

### React 版 Web UI (`rageval-rag web`)

Streamlit 版とは別に、同じデータ・同じ保存先を扱う React 製の統合 UI がある
(タブは「レビュー・一覧・分析」の3枚、キーボード操作対応)。

```bash
# webui/dist が無いとき (dist は .gitignore の対象): フロントエンドをビルド
cd webui && npm install && npm run build && cd ..

# 起動 (http://127.0.0.1:8765 が開く)
uv run rageval-rag web
```

> **注意 (分割前の画面のまま)**: `webui/dist` は rageval から分割する前 (2026-11-14) のビルドで、
> `webui/src` も分割前のまま変えていない (ナレッジグラフ用のタブ・トラックの切り替えを含む)。この環境に
> node が無くビルドできないため、画面の変更は Streamlit 版と webapi (Python) で行った。webapi は
> ナレッジグラフ用の派生欄とラベルを配らなくなったので、分割前の画面では次のとおり動く:
> - レビュー・一覧タブは動く。トラックの切り替えは送られても無視され、常に全件を表示する
> - **分析タブは、rag-verify 済みの問いを含むデータを開くと描画が止まる** (RAG検証の節が、配られなくなった
>   認定の状態のラベルを参照するため)。rag-verify 前のデータでは動く
>
> 分析には当面 Streamlit 版 (`stats`) を使う。画面を直すときは `webui/src` からナレッジグラフ用の
> タブ・表示を外してビルドし直す。

セットアップ・オプション・画面の使い方・トラブルシュートは [webui/README.md](webui/README.md) を参照
(分割前の画面の説明)。実装は [src/rageval_rag/webapi/](src/rageval_rag/webapi/) (FastAPI) と [webui/](webui/) (Vite + React)。

---

## QA データのスキーマ

[schema.py](src/rageval_rag/schema.py) の `QAItem`:

```python
class QAItem:
    qa_id: str                          # 安定ID: "auto_" + sha1(anchors + aspect + question)[:8]
    question: str
    answer: str
    rationale: list[Rationale]          # {doc_id, chunk_id, page, text} の配列。chunk_id は無ければ None

    # ===== 階層① 能力評価軸 =====
    category: list[CategoryName]        # Integration / Reasoning / Logic / Figure / Abstention
    aspect:   list[str]                 # 25観点のいずれか

    # ===== 階層② 診断軸 =====
    reasoning_complexity: ReasoningComplexity
        # multi_step / quantitative / negation / cause_effect / comparison / temporal + output_type
    retrieval_difficulty: RetrievalDifficulty
        # multi_doc / multi_chunk / low_locality / remote_reference / doc_volume_large
        # / chunk_size_large / abstraction_discrepancy / vocabulary_mismatch
    source_structure:     SourceStructure
        # tables_charts / complex_layout / specific_area_ref / logical_nesting
        # / large_enumeration / redundancy
    explainability:       Explainability
        # evidence_strictness: no-evidence | hier-ref | coord-ref | multi-ref

    # ===== 階層③ 難易度 =====
    retrieval_level: "Easy" | "Medium" | "Hard"   # rag-verify の実測で上書きされうる
    answer_level:    "Easy" | "Medium" | "Hard"   # filter の判定LLMが確定する
    difficulty_rationale: str

    business_scenario: str | None       # 旧データの互換のためだけに残置 (新規生成では使わない)

    # ===== 後付けの検証結果 =====
    rag_verification: RAGVerification | None   # rag-verify で後付け
    answer_grounding: AnswerGrounding | None   # answer-grounding で後付け
        # per_doc_sufficient {根拠単位: bool} / errors / judge_model / judge_raw / verified_at

    # ===== 運用メタ =====
    generation:    GenerationInfo       # model / prompt_version / generated_at
    filter_scores: FilterScores         # 判定LLMの各軸スコア + uniqueness + rationale_grounded
    review_status: "pending" | "accepted" | "edited" | "rejected"
    reviewed_by:   str | None
    reviewed_at:   datetime | None
```

QAItem は知らない欄を黙って捨てる。JSONL に欄を直接書き足しても、どこかの段を通すと消えるので、新しい欄はスキーマに足す。
分割前の rageval が書いた JSONL も読めるが、ナレッジグラフ用の欄は読み込み時に捨てられる。

---

## ディレクトリ

- [src/rageval_rag/](src/rageval_rag/) — Python 実装本体
  - [cli.py](src/rageval_rag/cli.py) — Typer エントリポイント (10コマンド: chunk / discover-patterns / generate / pipeline / filter / answer-grounding / rag-verify / review / stats / web)。既定モデルの解決もここ
  - [chunker.py](src/rageval_rag/chunker.py) — 文書 → チャンク + 参照識別子抽出 + 任意の LLM パターン発見
  - [azure_di.py](src/rageval_rag/azure_di.py) — Azure Document Intelligence (prebuilt-layout) ラッパー
  - [generate.py](src/rageval_rag/generate.py) — Stage 1: QA 生成と生成後の機械検品
  - [sampling.py](src/rageval_rag/sampling.py) — アンカーチャンク選択戦略・異文書対の文書スコープ規則・検索難易度の決定論的な算出
  - [filter.py](src/rageval_rag/filter.py) — Stage 2: 判定LLM + 重複検知 + 逐語根拠検証 + 誤結合検出
  - [evidence.py](src/rageval_rag/evidence.py) — 引用と原文チャンクの照合 (引用が名乗る文書の中だけで照合) と数値の表記ゆれ正規化
  - [enrich.py](src/rageval_rag/enrich.py) — 根拠チャンクの特定 (`rationale.chunk_id` の補完)
  - [answer_grounding.py](src/rageval_rag/answer_grounding.py) — leave-one-out による全根拠必須の判定
  - [rag_verify.py](src/rageval_rag/rag_verify.py) — vector RAG の実走検証 (密+BM25+リランカー) と検索難易度の実測化
  - [review_app.py](src/rageval_rag/review_app.py) — レビューUI (Streamlit)
  - [stats_app.py](src/rageval_rag/stats_app.py) — ダッシュボード (Streamlit)
  - [webapi/](src/rageval_rag/webapi/) — React 版 Web UI のバックエンド (FastAPI: 読み込み・根拠照合・レビュー保存 API) と表示ラベルの正本
  - [aspects.py](src/rageval_rag/aspects.py) — **25観点と5カテゴリの定義**
  - [schema.py](src/rageval_rag/schema.py) — `QAItem` / `Chunk` などの型定義
  - [llm.py](src/rageval_rag/llm.py) — vLLM / Azure / Anthropic 共通ラッパー (tenacity で3回まで再試行)
  - [prompts.py](src/rageval_rag/prompts.py) — frontmatter 付き Markdown プロンプトのローダ
- [prompts/](prompts/) — frontmatter 付き Markdown プロンプト
  - [generate.md](prompts/generate.md) — 生成プロンプト (25観点版)
  - [aspect_examples.md](prompts/aspect_examples.md) — 25観点ぶんの作問例 (generate.md へ差し込む)
  - [judge.md](prompts/judge.md) — `[ANSWERABILITY]` / `[LEAKAGE]` / `[GROUNDING]` / `[DIFFICULTY_MATCH]` セクション分割
  - [answer_grounding.md](prompts/answer_grounding.md) / [rag_verify.md](prompts/rag_verify.md) — leave-one-out 判定 / RAG 回答と照合
- [webui/](webui/) — React 版 Web UI のフロントエンド (Vite + React + TypeScript)。分割前の版のまま (上記の注意を参照)
- [data/seeds/doc_aliases.json](data/seeds/doc_aliases.json) — 文書名の別名台帳 (コミット対象)
- [data/docs/](data/docs/) — 元文書 (gitignore)
- [data/chunks/](data/chunks/) — チャンク済み JSONL (gitignore)
- [data/raw/](data/raw/) — 生成直後の QA (gitignore)
- [data/filtered/](data/filtered/) — フィルタ後 (gitignore)
- [data/reviewed/](data/reviewed/) — 人手レビュー済み (コミット対象)
- [tests/](tests/) — pytest (モジュールごとに `test_<モジュール名>.py`。LLM・埋め込みは偽物の呼び出しで置き換える)

## テスト

```bash
uv run pytest
# 触ったところだけ回すとき
uv run pytest -q tests/test_rag_verify.py tests/test_filter.py
```

`pythonpath` は `src` を見るよう [pyproject.toml](pyproject.toml) で設定済み。
