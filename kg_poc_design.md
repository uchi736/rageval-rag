# KG-PoC 設計書 — 型別定義表と認定の関門

最終更新: 2026-11-14

旧設計書 (`inherited-doodling-raccoon.md`、98a69b4 のコミット本文で名指し) は所在が分からなくなったため、
コードの正本 (`CERTIFY_BY_TYPE` / `CHECKS_BY_TYPE` / `LOO_DEMOTABLE_BY_TYPE`) と 2026-11-13 の点検結果から
書き起こした。**設計と実装が食い違ったら、コードより先にこの文書を直す。**

---

## 1. 原則

1. **札は実測で確定する。** 実測を記録するだけでなく、実測で合否を切る (認定の関門)。
2. **元のファイルからは捨てない。出題用の集合からは、素の検索で解けた問いを落とす。** 実測つきの元ファイルは記録として全問を残し、
   出題用の集合は `drop-solved` で作る (4-3, 2026-11-14 の方針変更。それまでは不認定も対照群として出題していた)。
3. **表に無いものは通さない。** 型・系統・述語の表引きは、載っていなければ不認定・例外・札なしに倒す。
4. **1回の呼び出しに1つの判断。** 判定と作文を同じ指示文に積まない。
5. **合成の正解は生成器の表から決定論的に組む。** 人が答えを書き足さない。食い違いのある素材は使わない (7章)。

---

## 2. 軸

| 軸 | 欄 | 値 | 決め方 |
|---|---|---|---|
| 問いの型 | `kg_query_type` | single_fact / multi_hop / aggregation / traceability / negation_exhaustive / **set_difference** / **versioning** | 素材の形で仮に決め、実走検証で確定 (multi_hop ⇄ single_fact) |
| 未知性 | `kg_novelty` | unknown_term / unknown_relation / procedural_relation | 述語集合が手順系だけなら procedural_relation。表記違いの対の2問目だけ unknown_term |
| 既知性 | `llm_knowledge` | known / unknown | `probe` |
| 供給系統 | `kg_path.source` | kg_covered / kg_missing / kg_decoy | 素材の取り元 |
| **集計区分** | 派生 `kg_eval_bucket(qa)` | 7型 + kg_missing + kg_decoy | 3章 |
| **関係の種類** | 派生 `relation_categories(qa)`、上書き用 `kg_relation_category` | taxonomy / composition / sequence / causal / identity / attribute | 5章 |
| **コーパス** | `corpus` | plant / synthetic | 合成の生成器が synthetic を付ける。未設定は None (旧データ) |

set_difference と versioning は **合成の雛形でだけ作る型** (`SYNTH_ONLY_QUERY_TYPES`)。
`generate` の既定配分・`kg-generate` の型表には入れない。

---

## 3. 集計区分 (おとりと参照漏れを型から切り離す)

おとりは生成時に `kg_query_type=negation_exhaustive` を借りている。kg_missing は multi_hop / single_fact を名乗る。
どちらも確かめている力が型と違う (おとり = 関係が無いと断る力、kg_missing = 知識グラフの拾いもらし) ので、
**札は据え置き、集計の軸だけ供給系統を優先する。**

```
kg_eval_bucket(qa) =
    kg_path.source           … source が kg_missing / kg_decoy のとき
    kg_query_type            … それ以外 (kg_path が無い手書き・合成も型で数える)
    None                     … 型も無い (一般系統)
```

- 認定表を引く `certify_key(qa)` は「kg_path が無ければ空文字、あれば kg_eval_bucket」。
- 画面・集計 (stats / web の KG タブ、一覧の札) は kg_eval_bucket で数える。
- 札を書き換えない理由: スキーマ・qa_id・既存テスト・本番ベンチのデータのハッシュを壊さないため。
- 本番ベンチ (graphrag `_bench/plant/eval_plant.py`) は予測ファイルの kg_query_type で数えており、
  おとり9問が否定・網羅に混ざっている。直すには qa_id でデータセットと結んで source を引く (別リポジトリ、未着手)。

---

## 4. 型別定義表

| 型 | 素材 (形) | 段3の型別規則 | LOO 降格 | 認定の条件 (実走検証、厳格な検索 = hybrid_rerank が前提の行は ★) | 作る所 |
|---|---|---|---|---|---|
| single_fact | multi_hop の降格先 (chain) / 合成は1辺 | なし | しない (降格先) | 常に認定 | 降格・合成 |
| multi_hop | 2辺の連鎖 (chain)。終端根拠に始点の語が無い | 中間を隠す・終端集中・語彙漏れ | kg_path 付きはしない | ★ 終端の文書片が上位 k に入らない **かつ** 素の検索付き生成が正答していない (judge_ok かつ answer_match ∉ {match}) | kg-generate・合成 |
| traceability | 2辺の連鎖 (chain) | 識別子の系列 | しない | 辺がある (段3で確認済み) | kg-generate・合成 |
| aggregation | 星 (star)。枝3〜8本、同一文書の2片以上 | 要素の網羅 | しない | ★ 要素の文書片の上位 k 被覆率 < 100% | kg-generate・合成 |
| negation_exhaustive | 除外の辺1本 (exclusion) | 除外の文言 | しない | 辺がある (段0/段1で確認済み) | kg-generate・合成 |
| set_difference | 星 (star)。枝 = 母集合の各要素 | (合成のみ・段3なし) | しない | ★ 母集合の要素の文書片の上位 k 被覆率 < 100% | 合成 |
| versioning | 連鎖 (chain)。旧版・改正・追加基準 → 現に効く規定 | (合成のみ・段3なし) | しない | ★ 素の検索付き生成が正答していない (judge_ok かつ answer_match ∉ {match}) | 合成 |
| (系統) kg_missing | 文書名+条番号の明示参照で、グラフに繋がりが無い対 | 中間を隠す | しない | 常に認定 (実在参照であることが供給条件) | kg-generate |
| (系統) kg_decoy | 似ているが参照もグラフ上の繋がりも無い対 | 棄権の明示・内部用語 | しない | 常に認定 (棄権が正解) | kg-generate |

LOO 降格の列は **kg_path 付きの問い** についての記述 (kg-generate・合成の問いは全て kg_path を持ち、
`loo_demotion_policy` が型を問わず降格を止める)。kg_path の無い問い (`generate` 由来・手書き) は
`LOO_DEMOTABLE_BY_TYPE` の表で決まり、multi_hop / aggregation / traceability / negation_exhaustive は
LOO の結果しだいで single_fact へ降格しうる (98a69b4 の監査時点の値のまま。set_difference / versioning は降格しない)。

### 4-1. multi_hop に答えの条件を足した理由

終端が検索で届かなくても、同じ事実が別の文書片にあれば素の検索付き生成は正答できる。そういう問いは経路が要らない
(段を繋がずに解ける近道。Trivedi ほか 2020 / 2022)。2026-11-13 の実測で、終端不達の4問のうち2問が素の検索で正答しており、
本番ベンチでも multi_hop は知識グラフの有無にかかわらず満点だった。

- **部分一致 (partial) は「正答していない」側に入れる。** 主要事実が欠けた答えは、検索付き生成がその問いを解いたとは言えない。
  派生区分 band v2 が partial を本丸から落とさないのと同じ立場。正答とみなす値は `RAG_SOLVED_MATCHES = {"match"}` の1か所に置く。
- **照合できなかった (judge_ok=False) は不認定。** 障害を「解けなかった」と読み替えて認定を水増ししない。
- **回答不能 (judge を呼ばず no_match・judge_ok=True) は正規の「解けなかった」。**
- kg_missing の multi_hop にはこの条件を掛けない (系統の目的が拾いもらしの測定で、認定行は系統で引く)。
- 判定モデルのぶれがそのまま認定数に出る (例: 正しい答えを no_match と判定した問いがある)。測り直しのときは判定モデルを記録と揃える。

### 4-2. 認定の掛け方

- `rag-verify` の中で1問ずつ掛ける (従来どおり)。
- 測り直さずに掛け直す入口 `rageval-rag certify --in <glob> [--out] [--dry-run]` を置く。
  保存済みの実測だけを読み、検索もモデルも呼ばない。書き込みは一時ファイル → 置き換え。
- 画面は certified だけを見ない。`certification_reason` が空なら **未適用**、kg_path が無ければ **対象外**。
  状態は 未適用 / 認定 / 不認定 / 対象外 の4つ。

---

### 4-3. 素の検索で解けた問いを落とす (2026-11-14)

出題用の集合には、厳格2段検索 (密+BM25 → 並べ替え → 上位10件) を渡した素の検索付き生成が**解けなかった問いだけ**を入れる。

```
rag_solved_state(qa) =
    unmeasured  … 実測が無い / 厳格2段検索でない / 照合できなかった (judge_ok=False)
    solved      … answer_match = match
    unsolved    … partial / no_match
```

- `rageval-rag drop-solved --in <glob…> --out <file> [--dry-run]` が unsolved だけを1本にまとめて書く。入力は書き換えない。
- unmeasured は「解けない」と言える実測が無いので残さない (原則3)。手書き4問は密検索だけの旧実測なのでここに入る。
- 型・系統・認定の結果は見ない。認定は「その型を名乗ってよいか」、こちらは「素の検索で答えが出たか」で、軸が別。
  おとりも単一事実も同じ基準で落とす。
- 44問に掛けた結果 (2026-11-14): 残す 22 / 落とす 18 / 実測なし 4 → `data/kg_unsolved_v1/dataset_kg_unsolved_v1.jsonl`。
  残った22問の区分: おとり 8、traceability 4、単一事実 3、multi_hop 2、参照漏れ 2、否定・網羅 2、集約 1。
- 注意: 実測は1回きりで、判定モデルのぶれをそのまま受ける (85c3d45e は正答なのに no_match と判定されて残っている)。
  判定モデルを替えて測り直したら、この命令をやり直す。

---

## 5. 関係の種類 (6種)

述語から機械的に引く。問いに付く札は、経路の辺の札のうち **最も特定的なもの** を主札とする。
優先順位: identity > sequence > causal > composition > taxonomy > attribute
(attribute は規範・条件・定義の地の関係で、他の種類が経路にあればそちらが問いの性格を決める)。
明示の欄 `kg_relation_category` があればそれを優先する (辺を持たない問い用)。

| 種類 | 述語 |
|---|---|
| taxonomy (分類・階層) | IS_A, BELONGS_TO, SUBCLASS_OF, INSTANCE_OF |
| composition (構成・部分) | PART_OF, HAS_PART_OF, HAS_MAIN_PARTS, HAS_ITEM, **HAS_STEP** (実態は科目・構成の列挙), CONSISTS_OF |
| sequence (順序・前後) | PRECEDES, SUPERSEDES, REPLACES, NEXT_STEP, FOLLOWS (順序の意味のとき) |
| causal (因果・依存) | CAUSES, CAUSED_BY, AFFECTS, ENABLES, PREVENTS, MITIGATES, CONTRIBUTES_TO, DEPENDS_ON, DETECTS, DETECTED_BY |
| identity (同一・別名) | SAME_AS, ALIAS_OF, HAS_FORMER_NAME, OFFICIAL_NAME |
| attribute (属性・条件・責任) | **REQUIRES**, REQUIRED_FOR, APPLIES_TO, APPLIES_WHEN, DOES_NOT_APPLY_TO, DEFINED_BY, DEFINES, **EXCLUDES**, HAS_ATTRIBUTE, BASED_ON, CALCULATED_BY, MEASURES, MEASURED_BY, VALIDATES, CONTROLS, MONITORS, PRODUCES, PRODUCED_BY, USED_FOR, SUBMITTED_TO, REGISTERS, PASSES_THROUGH, GOVERNED_BY, FOLLOWS (準拠の意味のとき) |
| 札なし | MENTIONS, NEXT, HAS_BODY, PART_OF_DOCUMENT, SUBORDINATE_TO, DESCRIBED_IN, **REFERENCES**, REFERS_TO, RELATED_TO, COMPARED_TO, SUBJECT_OF, INVOLVES, AFFILIATED_WITH, ISSUED_BY ほか書誌, SIMILAR_BUT_UNRELATED, NO_RELATION |

- **REQUIRES は attribute。** 原文の多数派が「〜でなければならない」「〜を受けた者」の規範要件。根拠法・取付の混入は承知の上。
- **FOLLOWS は目的語で分ける。** 目的語に 規格 / JIS / 日本産業規格 / 基準 / 指針 / 規程 / 規則 / 法 を含めば attribute (準拠)、それ以外は sequence (順序)。
  kg_path は節のラベルを持たないための近似。
- **REFERENCES は札なし。** 様式→条・準用元の指し示しで、関係の意味は残りの辺が持つ。
- 表に無い述語は札なし (None)。札なしだけの問いは主札なし。
- **偏りの注記:** kg-generate の骨格は依存系30種に限るので、taxonomy と identity は仕組みのうえで0問になる。
  これはコーパスの性質ではない。identity は表記違いの対 (6章) で代える。

---

## 6. 未知語 = 表記違いの対

- 別表記の取り出し元は **Neo4j の `aliases` 属性** (425節)。`surface_forms` は実体節の大半で空、
  `search_keys` と `SAME_AS` は意味の壊れた別表記 (破壊じん性試験→破壊性試験、低水位警報装置=低水位燃料遮断装置) が混じるので使わない。
- 3割の抽選はやめる。条件 (始点の正規表記が質問に逐語で出る・正規化しても同じでない・包含関係でない別表記がある) を満たせば
  **元の問いは書き換えずに残し、別表記の問いを複製として足す。**
- 複製: 質問だけ置き換え、正解・根拠・経路は同じ。`kg_novelty=unknown_term`、`retrieval_difficulty.vocabulary_mismatch=True`、
  qa_id は置き換えた質問で計算し直す (`auto_` + 16進8桁の形を保つ)。
  `kg_path.term_substitution = {canonical, used, base_qa_id, base_novelty}`。
- 複製にも段3の検品を掛け直す (質問文を見る規則があるため)。落ちたら複製だけ捨てる。
- 生成本数 (`max_items`) には元の問いだけを数える。複製は付録。
- `filter` の重複判定は、対の相手 (base_qa_id で結ばれた問い) を最大類似度の計算から外す。
- 集計では対を1単位として扱える (base_qa_id)。表記だけを変えたときの差が名寄せの効き。

---

## 7. 合成コーパスの問い (kg_synth_v2)

- 置き場: `data/kg_synth_v2/` (v1 は本番ベンチの比較が結びついているので触らない)。
- v1 の77問は質問・正解・根拠をそのまま引き継ぎ (qa_id 同一)、`kg_path`・`corpus=synthetic` を足す。
- `kg_path`: `snapshot_id="ground_truth@data/chunks_synth/_ground_truth_edges.json(edges=<N>)"`、
  `verifier_model="(ground-truth-edges)"`、`source="kg_covered"`、各辺の `verification_reason="生成器の正解辺から導出 (含意判定なし)"`。
  `source_chunk_id` は文書ID+見出しの前方一致で一意に引く。
- 型ごとの経路:
  - 因果 (multi_hop): 事例 -[CAUSED_BY]→ 第a条 (事例の文書片) / 第a条 -[REQUIRES]→ 要求 (条文の文書片)。**必ず2辺** (1辺だと型の確定が働かない)
  - 名寄せ (multi_hop): 旧称 -[SAME_AS]→ 正式名 (用語集) / 正式名 → 台帳・事例
  - 様式の参照 (traceability): 第a条 -[REQUIRES]→ 様式第n号 (第66条/第68条の様式表) / 様式第n号 -[SUBMITTED_TO]→ 提出先・保存期間 (様式集)。根拠 (rationale) は v1 のまま変えない
  - 工程の順序 (traceability): 工程p -[PRECEDES]→ 工程n (工程nの文書片) / 工程p -[HAS_ATTRIBUTE]→ 工程pの名前 (工程pの文書片)。
    終端を答えの工程名がある文書片にするための形 (条・様式を持たない工程もあるので「工程n → 条・様式」にはしない)
  - 集約 (aggregation): 中心 → 各要素 (star)
  - 否定 (negation_exhaustive): 除外の辺1本 (exclusion)
  - 単一ファクト対照: 1辺
- 新しい型 (文書は足さない。足すと graphrag 側の synth_v1 コレクションと合成の知識グラフの作り直しが要る):
  - **set_difference**: 生成器の表から集合を計算して作る (例: 提出先が同じ様式のうち保存期間が5年でないもの)。
  - **versioning**: 旧版規程の廃止日と様式番号の衝突、規程値と後から足された所内基準の差、準用の読み替えの差。
- **素材から外すもの (生成器由来の食い違い)**:
  - 青灘の規程の本文が「白波」を名乗る (SYN09 c0001-0003, c0034) / 第50条の条番号ずらし漏れ
  - 大量事例が別表第2に無い部位 (節炭器・ロータ・羽根車・ケーシング) の周期超過を原因にしている
  - 用語集「旧称は2018年以前のみ」に反し、2022〜2025年の事例が旧称を使う
  - 「旧第N条 = 現行第N条」の対応はコーパスに書かれていない (この前提に頼る問いは作らない)
  - 様式集の保存期間3年 (白波 様式第8・11・16号、青灘 第18・21・26号) が規程の記録保存 (作成の日から5年間) より短い。
    このため「提出先が保全実施責任者 − 保存期間5年」の集合の差は作らない
  - 判定は生成器の `_material_violation` 1か所で、新しい型の素材が当たれば例外で止まる。v1 の77問には掛けない (引き継ぎの方針)
- 出来上がり (2026-11-14): 93問 = v1 77 + 集合の差 8 + 版・改正 8。
- 測り直し: `rageval rag-verify --in data/kg_synth_v2/dataset_kg_synth_v2.jsonl --out data/kg_synth_v2/dataset_kg_synth_v2.rv.jsonl --chunks data/chunks_synth`
  (厳格な検索・上位10件・判定は JUDGE_MODEL)。認定はその中で掛かる。

---

## 8. 既知の積み残し

- 本番ベンチの型別集計を集計区分に揃える (graphrag 側)。
- 手書き4問 (kg_manual_v6) は kg_path を持たず、検索方式の記録も無い (上位5件の古い実測)。認定は対象外のまま。
- 既存44問の表記違いの対は、aliases で条件を満たすのが4問 (multi_hop 0)。作るには再生成が要る。
- 合成コーパスの食い違いを直すなら、コーパス再生成と graphrag 側の作り直しを1組で行う。
- 合成 v2 の測り直し (判定サーバ待ち)。いまは全93問が未適用。測る前に certify を掛けると、検索方式の記録が無い multi_hop・集合の差・版・改正は不認定に倒れる。
- filter で対の片方だけが落ちたときの扱い (対ごと落とすか、片方を単独で数えるか) は未定。
- 別表記が multi_hop の終端の文書片に出ていても素材は通る (段3の掛け直しまでが現仕様)。
- FOLLOWS の準拠の印「法」は「方法」にも当たる (目的語「試験方法」も attribute になる)。
