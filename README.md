# rageval-rag

社内ドキュメントから **RAG 評価用 QA データセット** を半自動で構築する CLI ツールキット。
チャンク化 → 生成 → 判定で絞り込み → (任意のプロービング・実走検証・認定) → 人手レビュー → 可視化、を
1コマンドずつ実行できる。生成から実走検証までを1本で流す `pipeline` もある。

設計の根拠は [rag_eval_dataset_plan.md](rag_eval_dataset_plan.md) / [rag_eval_dataset_r1_plan.md](rag_eval_dataset_r1_plan.md) を参照。
kg_poc トラックの型別定義表・認定の関門・関係の種類・合成の問いは [kg_poc_design.md](kg_poc_design.md) が正本
(設計と実装が食い違ったら、コードより先に設計書を直す)。

---

## 2つのトラック

このツールは **目的の違う2種類の評価セット** を同じパイプラインから作れる。
最初に「自分はどっちを作りたいのか」を決めてから読み進めると迷わない。

| 比較項目 | `general` トラック (既定) | `kg_poc` トラック |
|---|---|---|
| 何のための評価か | RAG が **広く** どんな質問形に弱いかを総合測定 | **KG-RAG が単純ベクター検索より勝てる** ことを示すための PoC 用 |
| 分類軸の数 | **25観点 × 5カテゴリ** の1階層分類 | **7クエリ型 × 3未知性** + プロービングで `LLM既知性 known/unknown`。`generate` で作るのは合成専用の2型を除く **5型 × 3 = 15セル**。集計区分・認定の状態・関係の種類は集計時に派生で出す |
| 軸の定義場所 | [aspects.py](src/rageval_rag/aspects.py) | [tracks/kg_poc.py](src/rageval_rag/tracks/kg_poc.py) (詳細は [kg_poc_design.md](kg_poc_design.md)) |
| 生成プロンプト | [prompts/generate.md](prompts/generate.md) | 通常: [prompts/generate_kg_poc.md](prompts/generate_kg_poc.md) / 既存KG起点: `prompts/kg_compose_*.md` (段1 合成判定) + `prompts/kg_write_qa*.md` (段2 作問) |
| 配分の指定 | 観点はループ毎にランダム抽選 | `--mix qt:nov=N,...` で明示。未指定なら15セルに等分 |
| 専用コマンド | `review` / `stats` | `kg-generate` / `review-kg` / `stats-kg` / `probe` (任意) / `certify` |
| QAItem 上の主タグ | `category[]` / `aspect[]` | `kg_query_type` / `kg_novelty` / `llm_knowledge` |
| 1ファイルの中で混在は? | スキーマ上は可だが**運用では禁止**(下記規約) | 同上 |

両方とも 4軸の診断タグ (推論複雑度 / 検索難易度 / 構造 / 説明可能性) と Easy/Medium/Hard 難易度は共通で付く。違うのは「主タグ」だけ。

> **運用規約: 1ファイル1トラック・置き場もトラック別に分ける。**
> 生成時の `--out` をトラック別に固定する (例: general → `data/raw_general/`、kg_poc → `data/raw_kg/`)。
> 同様に filter の `--out` も `data/filtered_general/` / `data/filtered_kg/` と分ける。
> 混在ファイルを作らなければ、`review` / `stats` の `--track` 切替に頼る場面はなくなる。

---

## 全体像 (どちらのトラックでも共通)

```
data/docs/         (元文書 .txt/.md/.pdf)
  │  ① chunk                                             ← トラック非依存
  ▼
data/chunks/       (チャンク JSONL, 1 doc = 1 ファイル)
  │  ② generate --track general|kg_poc                   ← ここで分岐
  │     kg-generate (kg_poc のみ。既存 Neo4j KG の経路を起点にする)
  ▼
data/raw/          (生成直後 QA JSONL, batch_YYYYMMDD_HHMM.jsonl)
  │  ③ filter                                            ← 判定LLM + 重複検知 (共通)
  ▼
data/filtered/     (合格 QA)
  │  ③' answer-grounding (任意。根拠を1つずつ伏せて、全根拠が答えに要るかを測る)
  │  ④  probe       (kg_poc のみ。llm_knowledge を後付け)
  │  ④' rag-verify  (任意、トラック非依存。vector RAG が解けるかを ground truth として測る。
  │                  kg_path 付きの問いには認定の関門もここで掛かる)
  │  ④" certify     (kg_poc。測り直さずに、保存済みの実測へ認定だけ掛け直す)
  │  ⑤ review / review-kg
  ▼
data/reviewed/     (人手 accept/edit/reject 済, コミット対象)
```

各段は同名のファイルに書き出すので、再実行で上書きされる。`stats` / `stats-kg` / `web` は
どの段の JSONL に対しても可視化できる。

`pipeline` は ②〜④' (generate → filter → relation_edges 付与 → answer-grounding と降格 → probe → rag-verify)
を1コマンドで流す。成果物は原石 (`<batch>.jsonl`) と全部入り (`<batch>.filtered.jsonl`) の2つだけで、
filter 以降はすべて全部入りファイルへ上書きで追記する (後述)。

---

## セットアップ

```bash
uv sync --extra dev
cp .env.example .env  # 後述の環境変数を埋める
```

Python 3.12+ / `uv` 0.8+。

### 環境変数 (`.env`)

方針はオンプレ完結・費用最小。生成も判定もオンプレの推論サーバを既定にし、Azure は判定の最後の逃げ道としてだけ残す。

| 用途 | 変数 | 既定値 / 例 |
|---|---|---|
| 生成LLM (vLLM, OpenAI互換) | `VLLM_ENDPOINT` (もしくは `VLLM_BASE_URL`) | `http://localhost:8000/v1` |
| 〃 | `VLLM_MODEL` | 未設定なら `google/gemma-4-26B-A4B-it` (generate / kg-generate / probe / rag-verify の回答役。Azure へは落ちない) |
| 〃 | `VLLM_API_KEY` | `dummy` (vLLM 既定で OK) |
| 〃 | `VLLM_TIMEOUT` | `300` |
| 判定LLM (オンプレ, **最優先**) | `JUDGE_MODEL` | filter / answer-grounding / probe の照合 / rag-verify の照合 / KG辺の含意判定の既定 |
| 〃 | `VLLM_MODEL_ENDPOINTS` | JSON `{モデル名: base_url}`。生成と判定で別の vLLM サーバを使うときの振り分け表。未登録のモデルは `VLLM_ENDPOINT` へ |
| 提供元の固定 | `LLM_PROVIDER` | `vllm` にすると、クラウド (Azure / Anthropic) へ解決される呼び出しを発呼せずに止める |
| 埋め込み (重複検知 / 多チャンク戦略 / rag-verify) | `VLLM_EMBEDDING_ENDPOINT` | `http://localhost:8003/v1` |
| 〃 | `VLLM_EMBEDDING_MODEL` | `cl-nagoya/ruri-v3-310m` |
| リランカー (rag-verify の2段目) | `RERANK_ENDPOINT` / `RERANK_MODEL` | `http://localhost:8006/v1` / `cl-nagoya/ruri-v3-reranker-310m`。両方あれば検索方式が `hybrid_rerank` になる |
| 判定LLM (Azure OpenAI, 最後の逃げ道) | `AZURE_OPENAI_ENDPOINT` / `AZURE_OPENAI_API_KEY` / `AZURE_OPENAI_API_VERSION` | — |
| 〃 | `AZURE_OPENAI_CHAT_DEPLOYMENT_NAME` | `JUDGE_MODEL` が無いときだけ判定の既定になる |
| 判定LLM (Claude) | `ANTHROPIC_API_KEY` | — |
| KG辺の含意判定モデル | `KG_PROVENANCE_MODEL` | 未設定なら `JUDGE_MODEL` → Azure配備 → `gpt-4.1-mini` の順でフォールバック |
| 既存KG (読み取り専用) | `NEO4J_URI` / `NEO4J_USER` / `NEO4J_PW` | — |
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

| コマンド | `general` で使う? | `kg_poc` で使う? | 役割 |
|---|:---:|:---:|---|
| `chunk` | ◯ | ◯ | 文書をチャンクに分割 |
| `discover-patterns` | ◯ | ◯ | コーパス固有の参照識別子を LLM に発見させる (任意) |
| `generate --track general` | ◯ | — | 25観点ベースで QA 生成 |
| `generate --track kg_poc [--mix ...]` | — | ◯ | 3軸ベースで QA 生成 (合成専用の型 set_difference / versioning は作らない) |
| `kg-generate` | — | ◯ | 既存Neo4j KGの経路・星・除外辺を原文で辺ごとに検証し、通過した素材から型別に QA 生成。表記違いの対 (未知語) も足す |
| `pipeline` | ◯ | ◯ | generate → filter → relation_edges 付与 → answer-grounding (降格) → probe → rag-verify を1本で流す。未判定が残れば工程の切れ目で止める |
| `filter` | ◯ | ◯ | 判定LLMで6軸スコアリング + 重複検知 + 根拠検証。`--reject-too-easy` / `--require-rag-fail` / `--require-rag-hit` / `--require-rationale-retrieved` で rag-verify 結果や難易度を使った絞り込みも可能 |
| `answer-grounding` | ◯ | ◯ | 根拠の文書を1つずつ伏せて (leave-one-out) 答えが決まるかを判定LLMで測り `answer_grounding` を付与。`--demote` で1つの根拠だけで解ける問いを single_fact へ降格 (kg_path 付きは動かさない) |
| `rag-verify` | ◯ | ◯ | 検索付きで vector RAG が解けるかを ground truth として測り `rag_verification` を付与 (トラック非依存)。kg_path 付きの問いには認定の関門も掛ける |
| `certify` | — | ◯ | 保存済みの実測に認定の関門だけを掛け直す (検索もモデルも呼ばない)。`--dry-run` で件数だけ見る |
| `drop-solved` | ◯ | ◯ | 保存済みの実測を読み、素の検索付き生成 (厳格2段検索・上位 k) が正答した問いを落として、解けない問いだけを `--out` に1本で書く。入力は書き換えない。厳格な検索の実測が無い問いは残さない |
| `probe` | — | ◯ | 素の LLM に同じ質問を投げて `llm_knowledge` を付与 |
| `review` | ◯ | — | レビューUI (general 用チェックリスト) |
| `review-kg` | — | ◯ | レビューUI (KG適性チェックリスト付き) |
| `stats` | ◯ | ◯ | ダッシュボード + レビュー統合 (3タブ: レビュー / 一覧 / 分析)。データセット・トラックは画面上で切替 |
| `stats-kg` | — | ◯ | `stats` の KG-PoC 既定版 (別名) |
| `web` | ◯ | ◯ | **React 版 Web UI** (Streamlit 版と同じ3タブ構成・同じ保存先。UI/UX を強化した別実装) |

> 1ファイルに両トラックの QA が混ざっていても、`review` / `stats` は `--track` で表示対象を
> 選べる (`general` | `kg_poc` | `all`、既定 `general`)。振り分けは `kg_query_type` /
> `kg_novelty` がセットされているかどうかで判定する ([review_app.py](src/rageval_rag/review_app.py) の `_filter_items_by_track`)。
> `review-kg` / `stats-kg` は `--track kg_poc` を固定した別名。

### 既存 KG 起点の生成 (`kg-generate`、推奨)

KG が既に構築済みなら、無関係なチャンク対から関係を推測させず、素材 (経路) を先に固定する。
`kg-generate` は次の順で処理し、生成に使った素材を `QAItem.kg_path` に保存する。

1. **素材列挙**: Neo4j から型に合った形の素材を読む (読み取りだけ)
   - multi_hop / traceability: 低ハブ・依存関係・出典チャンク非重複の2辺の連鎖 (`chain`)
   - aggregation: 中心から枝3〜8本の星 (`star`)
   - negation_exhaustive: 除外の辺1本 (`exclusion`)
   - kg_missing: 文書名+条番号の明示参照で、グラフに繋がりが無い対 / kg_decoy: 似ているが参照もグラフ上の繋がりも無い対 (要 `--anchor-pairs` / `--doc-aliases`)
2. **段0 両端含意**: 各辺の両端表記が `source_chunks` の原文にあるか、述語の意味と向きまで原文が含意するかを、生成とは別の `--provenance-model` で判定する
3. **段1 合成判定**: 素材が1本の関係として成り立つかを判定し、関係文 (`composition_reason`) を書く (`prompts/kg_compose_*.md`)
4. **段2 作問**: 型別の指示文 (`prompts/kg_write_qa*.md`) で QA を作る
5. **段3 機械検品**: 型別の規則 (中間を隠す・終端集中・語彙漏れ・要素の網羅など) と、全辺の根拠チャンクが `rationale` に逐語引用されているかの再照合

```bash
# 1つの型を作る
uv run rageval-rag kg-generate \
  --chunks data/chunks_plant \
  --out data/raw_kg/kg_covered \
  --n 20 --query-type multi_hop

# 型の配分をまとめて作る (--query-type / --n は無視される)
uv run rageval-rag kg-generate --chunks data/chunks_plant --out data/raw_kg/kg_covered \
  --mix "multi_hop=10,aggregation=8,traceability=5,negation_exhaustive=3"
```

`--query-type` / `--mix` に使える型は multi_hop / traceability / aggregation / negation_exhaustive / kg_missing / kg_decoy。
single_fact は multi_hop の降格先 (rag-verify で終端が検索に当たった問い)、set_difference / versioning は合成の雛形でだけ作る。

`NEO4J_URI` / `NEO4J_USER` / `NEO4J_PW` が必要。KGへの書き込みは行わない。
`--provenance-model` の既定は `KG_PROVENANCE_MODEL` → `JUDGE_MODEL` → Azure配備の順。
生成モデルと同じ判定モデルになるとCLIが警告する。誤り相関を避けるため、別系統のモデルを推奨する。

#### 未知語は表記違いの対で作る

未知語 (`unknown_term`) は抽選で質問を書き換えるのではなく、**元の問いを残したまま、別表記に置き換えた複製を足す**
([generate_kg.py](src/rageval_rag/generate_kg.py) の「unknown_term = 表記違いの対」の節、設計書6章)。

- 別表記の出どころは Neo4j の **`aliases` 属性だけ**。`surface_forms` は実体節の大半で空、`search_keys` と `SAME_AS` は
  意味の壊れた別表記 (破壊じん性試験→破壊性試験 など) が混じるので使わない。
- 条件: 始点の正規表記が質問に逐語で出る・字形を畳んでも正規表記と同じでない・包含関係でない別表記がある。
- 複製は質問だけを置き換え、正解・根拠・経路は元のまま。`kg_novelty=unknown_term`、`retrieval_difficulty.vocabulary_mismatch=True`、
  qa_id は置き換えた質問で計算し直す (`auto_` + 16進8桁)。対の結び付きは
  `kg_path.term_substitution = {canonical, used, base_qa_id, base_novelty}` に残る。
- 複製にも段3の検品を掛け直し、落ちたら複製だけ捨てる。`--n` (生成本数) には元の問いだけを数える。
- `filter` の重複判定は対の相手 (base_qa_id で結ばれた問い) を最大類似度の計算から外す (1語違いの対が両方落ちないように)。
- 集計では対を1単位として扱える。表記だけを変えたときの差が名寄せの効き。

---

## 共通段: チャンク化と参照識別子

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

## トラック A: `general` (25観点 × 5カテゴリ)

### A-1. 生成

```bash
uv run rageval-rag generate \
  --chunks data/chunks --out data/raw --n 50 \
  --model "$VLLM_MODEL" --track general
```

毎ループで25観点から1つを抽選し、その観点に応じた **アンカーチャンク選択戦略**
([sampling.py](src/rageval_rag/sampling.py)) で1〜3個のチャンクを選んで生成プロンプトに渡す:

| 戦略 | 適用観点 (内部値) |
|---|---|
| `MultiDocByEmbedding(n=3, sim_floor=0.5)` | `multi_source_integration` (複数情報源の統合) |
| `MultiDocByEmbedding(n=2, force_distinct_doc=True, sim_floor=0.55)` | `multi_doc_reference` (マルチドキュメント参照) |
| `SameDocRemote(n=2, gap=3)` | `remote_reference` (遠隔参照) |
| `ReferenceFollow(n=2)` | `standards_reference` (規格・規定番号参照) |
| `MultiDocByEmbedding(n=2)` | `multi_hop` (マルチホップ) |
| `SingleChunk` | 上記以外の20観点 |

さらに各観点には「適合述語」が紐づいており ([sampling.py](src/rageval_rag/sampling.py) の `ASPECT_COMPATIBILITY`)、
例えば `simple_table` には表マーカー (`|---`/`<table>`) を含むチャンクだけが渡される。
適合チャンクが無い場合は警告を出して全プールにフォールバック。

### A-2. 25観点の中身

[aspects.py](src/rageval_rag/aspects.py) より、内部値と日本語ラベル:

| カテゴリ | 観点 (内部値 → 日本語ラベル) |
|---|---|
| **統合 (Integration)** | `multi_source_integration` 複数情報源の統合 / `multi_doc_reference` マルチドキュメント参照 / `remote_reference` 遠隔参照 / `standards_reference` 規格・規定番号参照 |
| **推論 (Reasoning)** | `quantitative_calc` 数値計算 / `multi_hop` マルチホップ / `negation` 否定推論 / `causal` 因果推論 / `temporal` 時間推論 / `comparison_conditional` 比較・条件判断 |
| **論理 (Logic)** | `synonym_interpretation` 同義関係の解釈 / `numeric_inclusion` 数値包含関係 / `concept_inclusion` 概念包含関係 / `vocabulary_mismatch` 語彙ミスマッチ / `abstraction_gap` 抽象度の乖離 |
| **図表 (Figure)** | `simple_table` 単純表 / `complex_form` 複雑帳票 / `concept_diagram` 概念図・構成図 / `flowchart` フローチャート / `chart_graph` グラフ・チャート / `complex_layout` 複雑レイアウト / `large_enumeration` 大量列挙 |
| **棄権 (Abstention)** | `insufficient_evidence` 根拠不足 / `contradictory_evidence` 根拠の矛盾 / `fragmented_chunk` 不完全なチャンク区切り |

### A-3. レビューと可視化

```bash
uv run rageval-rag review --in "data/filtered/batch_*.jsonl"
uv run rageval-rag stats  --in data/raw   # ディレクトリ / 単一ファイル / glob どれもOK
# 表示対象トラックの切替: --track general|kg_poc|all (既定 general)
```

`review` / `stats` は既定で **general トラックの QA** (`kg_query_type` 未設定) だけを表示する。
`--track kg_poc` で KG QA のみ、`--track all` で両方を表示できる。

---

## トラック B: `kg_poc` (3軸 = クエリ型 × 未知性 × LLM既知性)

KG-RAG が単純ベクター検索より勝てる場面を **計画的に** 並べた評価セットを作るための専用トラック。
生成の入口は `generate --track kg_poc` (チャンクから自由生成) と `kg-generate` (既存 KG の素材から生成、推奨) の2つ。
合成コーパスの問いは生成器の表から決定論的に組む (後述「合成コーパスの問い」)。

### B-1. 生成

```bash
# 既定: 15セルへ等分
uv run rageval-rag generate \
  --chunks data/chunks --out data/raw --n 30 \
  --model "$VLLM_MODEL" --track kg_poc

# セルごとの本数を明示 (推奨)
uv run rageval-rag generate --track kg_poc --n 30 \
  --mix "multi_hop:unknown_relation=10, traceability:procedural_relation=8, aggregation:unknown_term=5"
```

`--mix` の文法: `<クエリ型>:<未知性>=<本数>` をカンマ区切りで列挙
([generate.py](src/rageval_rag/generate.py) の `parse_kg_mix`)。
合計が `--n` より少なければ指定セルから埋め足し、多ければ切り詰める。
合成専用の型 (set_difference / versioning) を書くとエラーで止まる。

### B-2. 軸の中身

[tracks/kg_poc.py](src/rageval_rag/tracks/kg_poc.py) より。型別の素材・検品・認定の条件は [kg_poc_design.md](kg_poc_design.md) の2〜5章。

**AXIS-1 クエリ型** (`kg_query_type`, 7値):

| 内部値 | ラベル | 何を見るか |
|---|---|---|
| `single_fact` | 単一ファクト | 一段で答えられるファクト確認 (基準点。multi_hop の降格先) |
| `multi_hop` | マルチホップ | 複数エンティティ・関係を辿る必要がある |
| `aggregation` | 一覧・集約 | 複数箇所にまたがる項目を一覧化 (ベクターRAGが弱い) |
| `traceability` | トレーサビリティ | 要求→手順→記録の追跡 (QMS固有) |
| `negation_exhaustive` | 否定・網羅 | 否定条件や網羅性 (高難度、少数で利く) |
| `set_difference` | 集合の差 | 母集合の要素を全て集め、条件に当たるものを除いた残りを問う (**合成のみ**) |
| `versioning` | 版・改正 | 旧版・改正・後から足された基準のうち、現に効く規定を見分ける (**合成のみ**) |

set_difference と versioning は合成の雛形でだけ作る型 (`SYNTH_ONLY_QUERY_TYPES`)。
`generate` の既定配分・`--mix`、`kg-generate` の型表には入らない。

**AXIS-2 未知性** (`kg_novelty`, 3値):

| 内部値 | ラベル | 何を見るか |
|---|---|---|
| `unknown_term` | 未知語 | 事前学習に無い語・表記揺れを KG のノードへ紐づけて解決 (kg-generate では表記違いの対の2問目だけに付く) |
| `unknown_relation` | 未知の関係 | 関係そのものが事前学習に無い (**KG導入の最も強い主張根拠**) |
| `procedural_relation` | 手順的関係 | 順序・条件・依存。typed-edge (precedes/requires/triggers) で表現 |

**AXIS-3 LLM既知性** (`llm_knowledge`, 2値, **プロービングで決定**):

| 内部値 | ラベル | 何を見るか |
|---|---|---|
| `known` | 既知 | RAG 無しでも LLM が答えられる質問 (KG の貢献が見えにくい) |
| `unknown` | 未知 | RAG 必須 (KG-RAG で改善余地がある主戦場) |

`generate` で作るのは 5型×3=15セル。生成時の事故防止 ([generate.py](src/rageval_rag/generate.py) の `generate_batch`):
- LLM がスペックを下げてくる (例: `multi_hop` 指示で `single_fact` を返す) のを防ぐため、
  `kg_query_type` / `kg_novelty` は生成後に上書きで再代入
- 質問/回答に「アンカーチャンクに無い 4文字以上の片仮名語」が混じった QA は破棄
  (`detect_fabricated_terms`)
- pydantic スキーマ違反 / JSON パース失敗もスキップして次の問へ

**派生の軸** (QAItem に列を足さず、集計時に関数で出す。画面と集計はこちらで数える):

| 軸 | 関数・欄 | 値 | 決め方 |
|---|---|---|---|
| 集計区分 | `kg_eval_bucket(qa)` | 7型 + `kg_missing` (グラフに無い参照) + `kg_decoy` (おとり) | `kg_path.source` が kg_missing / kg_decoy ならそれ、それ以外は `kg_query_type`。おとりは生成時に negation_exhaustive を、kg_missing は multi_hop / single_fact を名乗るが、確かめている力が型と違うので**札は据え置き、集計の軸だけ供給系統を優先する**。認定表もこの区分で引く |
| 認定の状態 | `certification_state(qa)` | 対象外 / 未適用 / 認定 / 不認定 | kg_path が無ければ対象外、`certification_reason` が空なら未適用、残りは `certified` の真偽。`certified` の既定 True は「未適用」でもあるので、`certified` だけで判断しない |
| 関係の種類 | `relation_categories(qa)` / `primary_relation_category(qa)`、上書き用の欄 `kg_relation_category` | taxonomy (分類・階層) / composition (構成・部分) / sequence (順序・前後) / causal (因果・依存) / identity (同一・別名) / attribute (属性・条件・責任) | kg_path の辺の述語から表 (`PREDICATE_CATEGORY`) で機械的に引く。主札は経路のうち最も特定的なもの (identity > sequence > causal > composition > taxonomy > attribute)。表に無い述語は札なし。kg-generate の骨格は依存系に限るので taxonomy と identity は仕組みのうえで0問になる |
| コーパス | `corpus` | plant / synthetic | 合成の生成器が synthetic を付ける。未設定 (None) は旧データ |

型ごとの認定の条件 (実走検証の結果で合否を切る。不認定でも捨てずに対照群として残し、「KG が要る」の集計から外すだけ):

| 集計区分 | 認定の条件 (★ = 厳格な検索 `hybrid_rerank` の実測が前提) |
|---|---|
| single_fact | 常に認定 |
| multi_hop | ★ 終端の文書片が上位 k に入らない **かつ** 素の検索付き生成が正答していない (judge_ok かつ answer_match が match でない。partial は「正答していない」側) |
| traceability / negation_exhaustive | 辺がある |
| aggregation | ★ 要素の文書片の上位 k 被覆率 < 100% |
| set_difference | ★ 母集合の要素の文書片の上位 k 被覆率 < 100% |
| versioning | ★ 素の検索付き生成が正答していない |
| kg_missing / kg_decoy | 常に認定 |

表に無い区分は不認定に倒す (fail-closed)。正本は [rag_verify.py](src/rageval_rag/rag_verify.py) の `CERTIFY_BY_TYPE`。

### B-3. プロービング (AXIS-3 を埋める, 任意)

`filter` 通過後の QA に対して、AXIS-3 (`llm_knowledge`) を付与する。
これをやらないと「KG-RAG の主戦場 = unknown」セルに何問あるかが分からない。

```bash
uv run rageval-rag probe \
  --in data/filtered/batch_YYYYMMDD_HHMM.jsonl
# --probe-model の既定は VLLM_MODEL、--judge-model の既定は JUDGE_MODEL (無ければ Azure 配備名)
# --out を省略すると --in を上書き
```

[probe.py](src/rageval_rag/probe.py) の流れ:

1. 質問だけ素の LLM (RAG 無し / チャンク非提示) に渡す → 候補回答を得る
2. 判定LLM に「候補回答 vs ground truth」を比較させ `match: known | unknown` を取得
3. `qa.llm_knowledge` にセット

候補が「不明」/空文字なら `unknown` とみなす保守的挙動。

### B-4. 認定だけを掛け直す (`certify`)

認定の関門は `rag-verify` の中で1問ずつ掛かる。型別表を直したあとや、関門が入る前に測った実測に認定を書き込みたいときは、
**測り直さずに** `certify` で掛け直す。保存済みの `rag_verification` と `kg_path` だけを読み、検索もモデルも呼ばない。

```bash
# まず件数だけ見る (書き込まない)
uv run rageval-rag certify --in "data/kg_covered_v3/*.filtered.jsonl" --dry-run

# 掛け直して上書き (--in は重ねて複数指定可)
uv run rageval-rag certify \
  --in "data/kg_covered_v3/*.filtered.jsonl" \
  --in data/kg_missing_v1/kgpath_20260803_212842.filtered.jsonl

# 別ファイルへ書く (入力が1ファイルのときだけ)
uv run rageval-rag certify --in data/kg_decoy_v1/kgpath_20260804_235328.filtered.jsonl --out /tmp/decoy.certified.jsonl
```

- ファイルごとに「認定 N / 不認定 M (型別内訳 ...)」を出し、最後に合計を出す。
- 書き込みは一時ファイル → 置き換え。`data/` は git 管理外で戻せないので、**先に `--dry-run`** で件数を確かめる。
- 何にも当たらない `--in` が1つでもあれば何も書かずに止まる (`--` を落とした `dry-run` の打ち間違いも止まる)。
  全ファイルを読み切って認定してから書くので、途中で不正な行に当たっても前のファイルだけ書き換わることはない。
- 上書きのとき、認定の対象 (kg_path 付きの問い) が0件のファイルは書き直さない。書き直すと値は同じでも既定値の欄が
  全行に足されてファイルのハッシュが変わるので、広い glob で `data/kg_synth_v1/` のような凍結ファイルを巻き込んでも壊さないため。
  kg_path の無い問いは対象外のまま。`--out` を付けたときは件数にかかわらず書く。
- `data/reviewed/` にレビューのミラーがあれば警告する。Web 版はミラーを読むので、ミラーにも掛けるなら `--in` に足す。
- 2回掛けても結果は同じ。型の確定 (multi_hop ⇄ single_fact) も同じ実測から掛け直す。


### B-4'. 素の検索で解けた問いを落とす (`drop-solved`)

出題用の集合には、素の検索付き生成で解けなかった問いだけを入れる (設計書 4-3)。保存済みの `rag_verification` だけを読み、検索もモデルも呼ばない。

```bash
uv run rageval-rag drop-solved --in "data/kg_covered_v3/*.filtered.jsonl" --in "data/kg_decoy_v1/*.filtered.jsonl" --dry-run
uv run rageval-rag drop-solved --in "data/kg_covered_v3/*.filtered.jsonl" --in "data/kg_decoy_v1/*.filtered.jsonl"     --out data/kg_unsolved_v1/dataset_kg_unsolved_v1.jsonl
```

- 落とす: 厳格2段検索 (`hybrid_rerank`) の実測で `answer_match=match` の問い。
- 残す: `partial` / `no_match` の問い。
- 残さない: 実測が無い・厳格2段検索でない・照合できなかった (`judge_ok=false`) 問い。件数は別に出る。
- 入力は書き換えない。`--out` に入力と同じファイルは指定できない。同じ qa_id が2つの入力にあると止まる。

### B-5. レビューと可視化

```bash
uv run rageval-rag review-kg --in "data/filtered/batch_*.jsonl"
uv run rageval-rag stats-kg  --in data/filtered
```

`review-kg` は **`kg_query_type` がセットされている QA だけ** を表示する。
チェックリストには KG 適性 (グラフ的アクセスが必要か / 文書中の実体か / 未知性タグが実態と合うか) が含まれる
([review_app.py](src/rageval_rag/review_app.py) の `_checklist_groups`)。
KG タブ・一覧の札は集計区分で数え、認定の状態 (対象外 / 未適用 / 認定 / 不認定) も並べて出す。

### B-6. 合成コーパスの問い (`kg_synth_v2`)

合成コーパス `data/chunks_synth/` (架空の白波／青灘火力発電所の規程・様式集・事例集) の問いは、LLM に作らせず
生成器 ([scripts/gen_synth_corpus.py](scripts/gen_synth_corpus.py)) の表と `_ground_truth_edges.json` から
[scripts/gen_synth_qa.py](scripts/gen_synth_qa.py) が決定論的に組む。人が答えを書き足さない。

```bash
# 既定の出力先は data/kg_synth_v2/dataset_kg_synth_v2.jsonl
uv run python scripts/gen_synth_qa.py
# 試しに別の場所へ書く
uv run python scripts/gen_synth_qa.py --out /tmp/kg_synth_v2.jsonl

# 測り直し (厳格な検索・上位10件・判定は JUDGE_MODEL)。認定はこの中で掛かる
uv run rageval-rag rag-verify \
  --in data/kg_synth_v2/dataset_kg_synth_v2.jsonl \
  --out data/kg_synth_v2/dataset_kg_synth_v2.rv.jsonl \
  --chunks data/chunks_synth
```

- v2 は93問: v1 の77問 (質問・正解・根拠・qa_id を一字一句引き継ぐ) + 合成専用の型 set_difference 8問 / versioning 8問。
- 全問に `kg_path` (正解辺から組んだ経路。`snapshot_id="ground_truth@data/chunks_synth/_ground_truth_edges.json(edges=220)"`、
  `verifier_model="(ground-truth-edges)"`、`source="kg_covered"`) と `corpus="synthetic"` が付く。
  辺の出典 (`source_chunk_id`) は文書ID+見出しの前方一致で一意に引く。
- 書き出す前に全問をスキーマで検証し、1問でも落ちたら何も書かない。
- 生成器由来の食い違い (青灘の規程が「白波」を名乗る・別表第2に無い部位の周期超過・旧称の年代 など。設計書7章) に当たる素材は使わない。
- `data/kg_synth_v1/` は本番ベンチの比較が結びついているので触らない。文書を足すと graphrag 側の `synth_v1` コレクションと
  合成の KG の作り直しが要るので、v2 も文書は足していない。

---

## 共通段: 判定で絞り込み (どちらのトラックでも同じ)

### `filter`

```bash
uv run rageval-rag filter \
  --in data/raw/batch_YYYYMMDD_HHMM.jsonl \
  --chunks data/chunks --out data/filtered
# --model の既定は JUDGE_MODEL (無ければ Azure 配備名)。claude-sonnet-4-6 等も指定可
```

判定軸 ([filter.py](src/rageval_rag/filter.py), [prompts/judge.md](prompts/judge.md)):

| 観点 | 種別 | 既定しきい値 |
|---|---|---|
| `answerability` | 1〜5 | `--answerability-min 4.0` |
| `grounding` | 1〜5 | `--grounding-min 4.0` |
| `leakage` | `pass`/`fail` | `--skip-leakage` で無効化可 |
| `difficulty_match` | `aligned`/`too_easy`/`too_hard` | 棄却条件には使わない (タグのみ) |
| `uniqueness` (埋め込みコサイン由来) | 0〜1 | `--uniqueness-max 0.92` 超で重複扱い (表記違いの対の相手は計算から外す) |
| `rationale_grounded` (決定論) | 0〜1 | `--rationale-grounded-min 0.5` |

`rationale_grounded` は判定LLMを使わず、QAItem の `rationale[].text` がアンカーチャンクに
**空白を無視してそのまま含まれているか** で照合 ([filter.py](src/rageval_rag/filter.py) の `compute_rationale_grounded`)。
既定は 0.5 で、半数以上の rationale が逐語で見つかれば通す (1.0 = 全件逐語必須、0.5 = 半数以上が逐語必須 (新既定)、判定LLMが整形した語順差を許容するために緩めた)。

`--skip-uniqueness` で埋め込み呼び出しを丸ごとスキップ。

### `answer-grounding` — 全根拠が答えに要るか (任意)

```bash
uv run rageval-rag answer-grounding --in data/filtered/batch_YYYYMMDD_HHMM.jsonl [--demote]
# --judge-model の既定は JUDGE_MODEL (無ければ Azure 配備名 → gpt-4.1)
# --out を省略すると --in を上書き
```

根拠の文書を1つずつ伏せて (leave-one-out)、残りの根拠だけで答えの固有値が決まるかを判定LLMが doc ごとに返す。
結果は `qa.answer_grounding` に残る。どの doc を伏せても答えが決まらない (= 全根拠が必要) ことが本丸の必要条件。
判定できなかった単位は `errors` に入り、本丸とは認めない (障害を「その根拠は必須」に倒さない)。
`--demote` を付けると、1つの根拠だけで解ける複数根拠の問いを single_fact へ降格する (`pipeline` は常に有効)。
降格してよい型は [answer_grounding.py](src/rageval_rag/answer_grounding.py) の `LOO_DEMOTABLE_BY_TYPE` の1か所で決まる (multi_hop / aggregation / traceability / negation_exhaustive。合成専用の2型は降格しない)。

> LOO は連鎖型の問いを系統的に降格する (終端だけで答えが書けるため)。kg_path 付きの問いは型を問わず LOO では動かさず、
> 経路の必要性は rag-verify の型確定と認定の関門で測る (設計書4章)。降格を見送った理由は `difficulty_rationale` に残る。

---

## 共通段: vector RAG での実走検証 (任意, 両トラック)

### `rag-verify` — 検索付きで解けるか ground truth として測る

生成→判定の LLM 自己ループから外れた信号を1本入れるための段。
「この QA は素の vector RAG でも解けてしまうのか」を実走で確かめ、結果を `qa.rag_verification`
として埋め込んでおく。kg_poc では「ベクター検索で解けない問い (= KG-RAG が活きる場面)」を
抜き出す根拠になり、general でも難易度タグの妥当性チェックに使える。

[rag_verify.py](src/rageval_rag/rag_verify.py) の流れ:

1. 質問を検索する。既定は本番 KG-OFF と同じ2段構成: 密ベクトル (Ruri, `VLLM_EMBEDDING_MODEL`) + BM25 の RRF 融合で候補プールを取り、
   `RERANK_ENDPOINT` / `RERANK_MODEL` があれば交差エンコーダで並べ直して上位 k を選ぶ (`hybrid_rerank`)。リランカーが無ければ `hybrid`
2. 上位 k チャンクだけを根拠に RAG モデル (`--rag-model`、既定 `VLLM_MODEL`) が回答
3. 「回答不能」「不明」「該当なし」等の言い回しは無回答扱いに正規化 ([rag_verify.py の `_is_unable_answer`](src/rageval_rag/rag_verify.py))
4. 判定LLM (`--judge-model`、既定 `JUDGE_MODEL`) が ground truth と候補回答を照合し `match` / `partial` / `no_match` を返す。
   照合できなかったときは `judge_ok=false` (「解けなかった」とは区別する)
5. **検索命中は2粒度で記録**: 根拠と同じ doc_id のチャンクが上位に居れば `retrieval_hit_doc=true`、全根拠について根拠本文を逐語で含むチャンクが上位に居れば `retrieval_hit_chunk=true` (本命指標)
6. `--update-labels` (既定) なら、実測から `retrieval_level` を上書きし、kg_path 付きの問いは型を確定 (連鎖の終端が上位 k に入った multi_hop は single_fact へ降格) してから認定の関門を掛ける
7. 1問ずつ追記書き出しなので、長時間バッチが Ctrl-C / API 全断で途中で死んでも処理済み分は残る

```bash
uv run rageval-rag rag-verify \
  --in data/filtered/batch_YYYYMMDD_HHMM.jsonl \
  --chunks data/chunks
# --top-k の既定は 10 (本番 KG-OFF の fetch→rerank→top10 に合わせた)
# --rag-model の既定は VLLM_MODEL、--judge-model の既定は JUDGE_MODEL (無ければ Azure 配備名)
# --out を省略すると --in を上書き
```

書き込まれる `qa.rag_verification` ([schema.py](src/rageval_rag/schema.py) `RAGVerification`):

| フィールド | 中身 |
|---|---|
| `top_k` | 検索で見た上位件数 |
| `retrieved_chunk_ids` | 実際に渡したチャンクID列 (順位保持) |
| `retrieval_mode` | 検索方式。`dense` (旧、記録の無い旧データもこれとして読む) / `hybrid` / `hybrid_rerank`。認定の★行は `hybrid_rerank` が前提 |
| `retrieval_hit_doc` | 根拠と同じ doc_id のチャンクが上位 k に1個でも入ったか (bool) |
| `retrieval_hit_chunk` | **全ての根拠**について、根拠本文を逐語で含むチャンクが上位 k に入ったか (2026-08-01 に「いずれか1件」から変更)。**KG-RAG の検索健全性を見る本命指標** |
| `retrieval_hit_ratio` | 逐語一致した根拠の割合 (部分命中を捨てずに持つ)。1.0 = `retrieval_hit_chunk` |
| `retrieval_hit` | 旧フィールド。既存 JSONL との互換のため残置 (`retrieval_hit_doc` と同じ値) |
| `rag_answer` | RAG モデルが top-k から書いた回答文 (回答不能や API 失敗時は空文字) |
| `answer_match` | 判定LLMの照合結果。`match` / `partial` / `no_match` |
| `judge_raw` | 判定LLMが返した生の verdict 文字列。想定外応答 (例: `matched`) のときの事後検証用 |
| `judge_ok` | 判定LLMが正常に判定を返したか。false は「照合できなかった」で、障害由来の no_match を KG候補や認定に数えないための旗 |
| `rag_model` / `judge_model` / `verified_at` | 実行時メタ |

> **2粒度の使い分け**: 1文書が50チャンクを超えるコーパス (プラント技報など) では、根拠と無関係な章のチャンクが上位に入っただけで `retrieval_hit_doc` が真になり過大評価になる。本命の検索健全性は `retrieval_hit_chunk` を見る。

### `filter` で活用する (再フィルタ用フラグ)

`rag-verify` 実行後の JSONL をもう一度 `filter` にかければ、検証結果で絞り込める。
`rag_verification` が未付与の QA に対してこれらのフラグを指定したときは警告を出して条件を無視する
ので、未実行ファイルに当てて全件 drop する事故は起きない ([filter.py](src/rageval_rag/filter.py))。

| フラグ | 残す条件 | 主な使いどころ |
|---|---|---|
| `--require-rag-fail` | `answer_match == "no_match"` | vector RAG が解けない問いだけを残す (KG-RAG が活きる主戦場の抽出) |
| `--require-rag-hit` | `answer_match == "match"` | vector RAG で解ける問いだけを残す (難易度タグの動作確認用) |
| `--require-rationale-retrieved` | `retrieval_hit_chunk == true` (旧データは `retrieval_hit` にフォールバック) | 根拠本文を逐語で含むチャンクが上位 k に入ったものだけ残す (検索健全性で切り出し) |
| `--reject-too-easy` | `difficulty_match != "too_easy"` | 判定LLMが「易しすぎる」と判定した QA を落とす (rag-verify 不要、難易度ベース) |

> `--require-rag-fail` と `--require-rag-hit` は相反する条件なので、同時指定すると CLI がエラーで早期に弾く。rag_verification がまだら (一部の QA だけに付いている) 状態では、未付与の件数を警告で出した上で「rag-verify 済みの QA だけ」に条件を適用する。

### 集計画面の「RAG検証」タブ

`stats` / `stats-kg` で開くダッシュボードには **RAG検証** タブが追加されている ([stats_app.py の `_render_rag_verify_tab`](src/rageval_rag/stats_app.py))。表示内容:

- 健全性 KPI (検証済QA / 一致 / 部分一致 / 不一致(KG候補))
- 一致判定の分布 (緑=一致 / 黄=部分一致 / 赤=不一致) と検索命中の分布
- 観点別の判定割合 (不一致率の高い観点を上にソート)
- **KG候補リスト**: `判定LLMが答えあり (≥4) または未判定 + 不一致` の QA を表で列挙。QA-ID / 観点 / 質問 / 正答 / RAGの回答 / 検索命中 / 答えやすさ の列を持ち、これを目視確認すれば KG-RAG が活きる問いの当たりが付く

rag_verification が無いデータを開いた場合は警告だけ出して何も表示しない。

---

## 一括実行: `pipeline`

```bash
uv run rageval-rag pipeline \
  --chunks data/chunks_plant --out data/raw_kg/batch_v1 \
  --n 25 --track kg_poc [--mix "..."]
# 既存の raw から始めるなら --in <raw.jsonl> (generate を飛ばす)
```

順に generate → filter → relation_edges 付与 (決定論) → answer-grounding (`--demote` 相当) → probe → rag-verify を流す。
`--model` (既定 `VLLM_MODEL`) は生成・probe・RAG 回答に、`--judge-model` (既定 `JUDGE_MODEL`) は filter / answer-grounding / probe 照合 / rag-verify 照合にまとめて使う。
成果物は `<out>/<batch>.jsonl` (原石) と `<out>/<batch>.filtered.jsonl` (全部入り) の2つだけ。

判定 (LLM) が失敗した QA はラベルを付けずに残し、工程の切れ目 (answer-grounding / probe / rag-verify の後) で
未判定が残っていれば止める。障害のまま先へ進めると「未判定」が集計から漏れ、全件検証済みのように見えるため。
`--allow-partial` を付けると警告だけ出して最後まで流す。

---

## React 版 Web UI (`rageval-rag web`)

Streamlit 版とは別に、同じデータ・同じ保存先 (`data/reviewed/<元ファイル名>`) を扱う
React 製の統合 UI がある。タブは「レビュー (主作業)・一覧・分析」の3枚。
データセットは **画面上で** 切り替えられ (起動し直し不要)、根拠の照合先チャンクは
引用が一致する `data/chunks*` を自動判定する。レビューはキーボード操作
(`A` 採用 / `E` 修正 / `R` 却下 / `N` 次の未判定 / `←→` 移動) に対応。

```bash
# 初回のみ (と webui/src を変えたあと): フロントエンドをビルド
cd webui && npm install && npm run build && cd ..

# 起動 (http://127.0.0.1:8765 が開く)
uv run rageval-rag web
```

セットアップ・オプション・画面の使い方・トラブルシュートは
**[webui/README.md](webui/README.md)** を参照。実装は
[src/rageval_rag/webapi/](src/rageval_rag/webapi/) (FastAPI) と [webui/](webui/) (Vite + React)。

---

## 共通段: レビューUI 共通の振る舞い

`review` / `review-kg` / `stats` のレビュー画面 ([review_app.py](src/rageval_rag/review_app.py) の `render_review_panel`):

- **上部ストリップ**: 進捗バー + 採用/修正/却下/未判定の集計 + 「未判定のみ表示」トグル + 「次の未判定へ」ボタン
- **左ナビ**: 全問(または未判定のみ)のリスト。⚪🟢🔵🔴 のマーク付き、クリックで移動
- **右本体**: ① 質問と回答 (修正モードでテキストエリア化) → ② 裏取り (アンカーチャンクを黄色ハイライト + rationale ごとの逐語一致 ✓✗) → ③ 減点式チェックリスト + 採用/修正/却下
- **折り畳み**: 難易度根拠 / 判定LLMスコア / 生 JSON

判定は即座に `data/reviewed/<元ファイル名>.jsonl` へ保存され、次の問いへ進む。
`--in` は glob 可 (最新一致ファイルを開く)。`stats` の3タブ版では画面のサイドバーから
データセット・トラック・照合先チャンクを切り替えられる (照合先は「自動」で引用の一致する
`data/chunks*` を選ぶ)。React 版 (`rageval-rag web`) も同じ操作系・同じ保存先。

---

## QA データのスキーマ

[schema.py](src/rageval_rag/schema.py) の `QAItem` 抜粋。**主タグ部分がトラックで分かれる** ことに注意:

```python
class QAItem:
    qa_id: str                          # 安定ID: sha1(anchors + 主タグ + question)[:8]
    question: str
    answer: str
    rationale: list[Rationale]          # {doc_id, page, text} の配列

    # ===== 階層① 能力評価軸 (general トラックで埋まる) =====
    category: list[CategoryName]        # Integration / Reasoning / Logic / Figure / Abstention
    aspect:   list[str]                 # 25観点のいずれか

    # ===== 階層② 診断軸 (両トラック共通) =====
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

    # ===== 階層③ 難易度 (両トラック共通) =====
    retrieval_level: "Easy" | "Medium" | "Hard"   # rag-verify の実測で上書きされうる
    answer_level:    "Easy" | "Medium" | "Hard"
    difficulty_rationale: str

    # ===== kg_poc トラック専用 (general では None) =====
    kg_query_type: KGQueryType | None   # single_fact / multi_hop / aggregation / traceability
                                        # / negation_exhaustive / set_difference / versioning (末尾2つは合成のみ)
    kg_novelty:    KGNovelty   | None   # unknown_term / unknown_relation / procedural_relation
    llm_knowledge: "known" | "unknown" | None   # probe で後付け
    kg_path: KGPathProvenance | None    # kg-generate / 合成の生成器が付ける素材の記録
        # snapshot_id / path_text / edges[{subject, predicate, object, source_chunk_id, verification_reason}]
        # / verifier_model / verified_at
        # / source: kg_covered | kg_missing | kg_decoy      (供給系統。集計区分の元)
        # / shape:  chain | star | exclusion                (素材の形)
        # / composition_reason                              (段1 が書いた関係文)
        # / term_substitution: {canonical, used, base_qa_id, base_novelty}  (表記違いの対の2問目だけ)
        # / certified: bool, certification_reason: str      (認定の関門の結果。理由が空 = 未適用)
    kg_relation_category: KGRelationCategory | None  # 関係の種類の上書き札 (辺を持たない問い用)。None = 述語から派生
    corpus: "plant" | "synthetic" | None             # 出題元のコーパス。None = 未設定 (旧データ)

    # ===== 後付けの実測 (両トラック共通) =====
    rag_verification: RAGVerification | None   # rag-verify で後付け
    answer_grounding: AnswerGrounding | None   # answer-grounding で後付け
        # per_doc_sufficient {doc_id: bool} / errors / judge_model / judge_raw / verified_at
    relation_edges: list[RelationEdge]         # sampling / enrich で注入 (参照語で結んだチャンク対)

    # ===== 運用メタ (両トラック共通) =====
    generation:    GenerationInfo       # model / prompt_version / generated_at
    filter_scores: FilterScores         # 判定LLMの各軸スコア
    review_status: "pending" | "accepted" | "edited" | "rejected"
    reviewed_by:   str | None
    reviewed_at:   datetime | None
```

QAItem は知らない欄を黙って捨てる。JSONL に欄を直接書き足しても、どこかの段を通すと消えるので、新しい欄はスキーマに足す。

**トラックの判定ロジック** ([review_app.py](src/rageval_rag/review_app.py) の `_filter_items_by_track`):
`kg_query_type` か `kg_novelty` のどちらかが non-None なら kg_poc、両方 None なら general。

---

## ディレクトリ

- [kg_poc_design.md](kg_poc_design.md) — **kg_poc トラックの設計書** (型別定義表・認定の関門・関係の種類・表記違いの対・合成の問い)
- [src/rageval_rag/](src/rageval_rag/) — Python 実装本体
  - [cli.py](src/rageval_rag/cli.py) — Typer エントリポイント (16コマンド: chunk / discover-patterns / generate / kg-generate / pipeline / filter / probe / answer-grounding / rag-verify / certify / drop-solved / review / review-kg / stats / stats-kg / web)。既定モデルの解決もここ
  - [chunker.py](src/rageval_rag/chunker.py) — 文書 → チャンク + 参照識別子抽出 + 任意の LLM パターン発見
  - [azure_di.py](src/rageval_rag/azure_di.py) — Azure Document Intelligence (prebuilt-layout) ラッパー
  - [generate.py](src/rageval_rag/generate.py) — Stage 1: QA 生成 (両トラック対応)
  - [kg.py](src/rageval_rag/kg.py) — 既存Neo4j KGの読み取り・素材 (経路・星・除外辺) の列挙・辺の原文含意検証
  - [generate_kg.py](src/rageval_rag/generate_kg.py) — 検証済みKG素材 → 段1 合成判定 → 段2 作問 → 段3 検品、表記違いの対
  - [sampling.py](src/rageval_rag/sampling.py) — アンカーチャンク選択戦略
  - [filter.py](src/rageval_rag/filter.py) — Stage 2: 判定LLM + 重複検知 + 逐語根拠検証
  - [enrich.py](src/rageval_rag/enrich.py) — relation_edges の決定論的な付与
  - [answer_grounding.py](src/rageval_rag/answer_grounding.py) — leave-one-out による全根拠必須の判定と降格
  - [rag_verify.py](src/rageval_rag/rag_verify.py) — vector RAG の実走検証・型の確定・認定の関門 (`CERTIFY_BY_TYPE`)
  - [probe.py](src/rageval_rag/probe.py) — kg_poc 用 LLM プロービング
  - [review_app.py](src/rageval_rag/review_app.py) — レビューUI (general / kg_poc の両モード)
  - [stats_app.py](src/rageval_rag/stats_app.py) — ダッシュボード (general / kg_poc の両モード)
  - [webapi/](src/rageval_rag/webapi/) — React 版 Web UI のバックエンド (FastAPI: 読み込み・根拠照合・レビュー保存 API)
  - [aspects.py](src/rageval_rag/aspects.py) — **general トラックの 25観点定義**
  - [tracks/kg_poc.py](src/rageval_rag/tracks/kg_poc.py) — **kg_poc トラックの 3軸定義と派生の軸** (集計区分・認定の状態・関係の種類)
  - [schema.py](src/rageval_rag/schema.py) — `QAItem` / `Chunk` などの型定義
  - [llm.py](src/rageval_rag/llm.py) — vLLM / Azure / Anthropic 共通ラッパー (tenacity で3回まで再試行)
  - [prompts.py](src/rageval_rag/prompts.py) — frontmatter 付き Markdown プロンプトのローダ
- [prompts/](prompts/) — frontmatter 付き Markdown プロンプト
  - [generate.md](prompts/generate.md) — **general** 用生成プロンプト
  - [generate_kg_poc.md](prompts/generate_kg_poc.md) — **kg_poc** 用生成プロンプト
  - `kg_compose_{chain,star,exclusion}.md` — **kg-generate 段1** (素材が1本の関係として成り立つかの判定)
  - `kg_write_qa{,_star,_trace,_negation,_decoy}.md` — **kg-generate 段2** (型別の作問)
  - [generate_kg_path.md](prompts/generate_kg_path.md) — 既存KG経路起点の一体型プロンプト (`kg_path_v2.2`)。段1+段2 の比較基準として残置
  - [judge.md](prompts/judge.md) — `[ANSWERABILITY]` / `[LEAKAGE]` / `[GROUNDING]` / `[DIFFICULTY_MATCH]` セクション分割 (両トラック共通)
  - [answer_grounding.md](prompts/answer_grounding.md) / [rag_verify.md](prompts/rag_verify.md) — leave-one-out 判定 / RAG 回答と照合
  - [probe.md](prompts/probe.md) — `[PROBE]` + `[JUDGE_MATCH]` セクション (kg_poc 専用)
- [scripts/](scripts/) — 合成コーパスの生成器 ([gen_synth_corpus.py](scripts/gen_synth_corpus.py) → `data/chunks_synth/`) と合成の問い ([gen_synth_qa.py](scripts/gen_synth_qa.py) → `data/kg_synth_v2/`)
- [webui/](webui/) — React 版 Web UI のフロントエンド (Vite + React + TypeScript)。マニュアルは [webui/README.md](webui/README.md)
- [data/docs/](data/docs/) — 元文書 (gitignore)
- [data/chunks/](data/chunks/) — チャンク済み JSONL (gitignore)
- [data/seeds/seeds.json](data/seeds/seeds.json) — Gold Seed (人手で拡張する Few-Shot 用)
- [data/raw/](data/raw/) — 生成直後の QA (gitignore)
- [data/filtered/](data/filtered/) — フィルタ後 (gitignore)
- [data/reviewed/](data/reviewed/) — 人手レビュー済み (コミット対象)
- [tests/](tests/) — pytest (モジュールごとに `test_<モジュール名>.py`。LLM・埋め込み・Neo4j は偽物の呼び出しで置き換える)

## テスト

```bash
uv run pytest
# 触ったところだけ回すとき
uv run pytest -q tests/test_rag_verify.py tests/test_kg_poc.py
```

`pythonpath` は `src` を見るよう [pyproject.toml](pyproject.toml) で設定済み。
