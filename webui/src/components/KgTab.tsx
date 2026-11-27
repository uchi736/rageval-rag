import { CAT_VARS, CERTIFICATION_STATE_COLORS, LLM_KNOWLEDGE_COLORS } from "../colors";
import type { Labels, QAItem } from "../types";
import { ALL_CERTIFICATION_STATES, enumOrder } from "../types";
import { NO_RELATION_CATEGORY, bucketLabel, isKg, relationCategoryLabel } from "../util";
import { DistBar, Heatmap, Legend, StackRow, StatTile } from "./charts";

export default function KgTab({ items, labels }: { items: QAItem[]; labels: Labels }) {
  const kgItems = items.filter(isKg);
  if (kgItems.length === 0) {
    return (
      <div className="empty-note">
        KG-PoC トラックの QA が見つかりません。<span className="mono">uv run rageval-rag generate --track kg_poc</span> で生成してください。
      </div>
    );
  }

  const nProbed = kgItems.filter((it) => it.llm_knowledge != null).length;
  const nUnknown = kgItems.filter((it) => it.llm_knowledge === "unknown").length;

  // ---- 認定の状態 (配信側の派生欄 certification_state をそのまま数える) ----
  const certStates = enumOrder(labels.certification_state_labels, ALL_CERTIFICATION_STATES);
  const nCert = (s: string, pool: QAItem[] = kgItems) =>
    pool.filter((it) => it.certification_state === s).length;
  const certColor = (s: string) => CERTIFICATION_STATE_COLORS[s] ?? "var(--muted)";
  const certName = (s: string) => labels.certification_state_labels[s] ?? s;
  const uncertified = kgItems.filter((it) => it.certification_state === "uncertified");

  // ---- 集計区分 × 未知性 (2026-11-13) ----
  // 行は集計区分。おとりは否定・網羅、グラフに無い参照は multi_hop / single_fact の札を
  // 借りているが、確かめている力が型と違うので系統の行で数える (設計書3章)。
  const buckets = labels.all_kg_eval_buckets;
  const xLabels = labels.all_kg_novelty.map((n) => labels.kg_novelty_labels[n] ?? n);
  const yLabels = buckets.map((b) => labels.kg_eval_bucket_labels[b] ?? b);
  const cell = (b: string, nov: string) =>
    kgItems.filter((it) => it.kg_eval_bucket === b && it.kg_novelty === nov);
  const values = buckets.map((b) => labels.all_kg_novelty.map((nov) => cell(b, nov).length));
  const unknownValues = buckets.map((b) =>
    labels.all_kg_novelty.map((nov) => cell(b, nov).filter((it) => it.llm_knowledge === "unknown").length),
  );
  const certifiedValues = buckets.map((b) =>
    labels.all_kg_novelty.map((nov) => nCert("certified", cell(b, nov))),
  );
  const inMatrix = values.flat().reduce((s, v) => s + v, 0);

  // ---- 関係の種類 (主札) ----
  const relKeys = [...labels.all_kg_relation_categories, NO_RELATION_CATEGORY];
  const relColor = (k: string, i: number) =>
    k === NO_RELATION_CATEGORY ? "var(--muted)" : CAT_VARS[i % CAT_VARS.length];
  const relRows = relKeys.map((k, i) => ({
    key: k,
    label: relationCategoryLabel(k === NO_RELATION_CATEGORY ? null : k, labels),
    count: kgItems.filter((it) => (it.primary_relation_category ?? NO_RELATION_CATEGORY) === k).length,
    color: relColor(k, i),
    hint:
      k === NO_RELATION_CATEGORY
        ? "経路の辺が札なしの述語だけ (おとり・参照だけ) か、経路の記録が無く明示の札も無い問い"
        : labels.kg_relation_category_descriptions[k],
  }));

  // ---- 区分別の認定 (件数のある区分だけ) ----
  const bucketRows = buckets
    .map((b) => ({ b, pool: kgItems.filter((it) => it.kg_eval_bucket === b) }))
    .filter((r) => r.pool.length > 0);
  // 区分 (型も供給系統も) の無い KG 問いは表に入らない。行列と同じく件数を書き添えて、
  // 表の合計が上のタイルと合わない理由を残す (2026-11-14)
  const nNoBucket = kgItems.filter((it) => !buckets.includes(it.kg_eval_bucket ?? "")).length;

  return (
    <div>
      <div className="tile-row">
        <StatTile label="KG-PoC 総数" value={kgItems.length} />
        <StatTile label="プロービング済" value={`${nProbed}/${kgItems.length}`} />
        <StatTile
          label="LLM未知 (RAG必須)"
          value={nUnknown}
          delta="KG-RAG の主戦場"
          tone={nUnknown > 0 ? "good" : "plain"}
        />
      </div>

      <div className="tile-row">
        <StatTile
          label={`${certName("certified")} (KG が要る)`}
          value={nCert("certified")}
          tone={nCert("certified") > 0 ? "good" : "plain"}
        />
        <StatTile
          label={`${certName("uncertified")} (対照群として保持)`}
          value={nCert("uncertified")}
          delta={nCert("uncertified") > 0 ? "「KG が要る」の集計から外す" : undefined}
        />
        <StatTile
          label={`${certName("pending")} (理由が空)`}
          value={nCert("pending")}
          tone={nCert("pending") > 0 ? "bad" : "plain"}
          delta={nCert("pending") > 0 ? "認定の関門をまだ掛けていない" : undefined}
        />
        <StatTile
          label={`${certName("not_applicable")} (経路の記録なし)`}
          value={nCert("not_applicable")}
        />
      </div>

      {nProbed === 0 && (
        <div className="banner info">
          <span className="mono">uv run rageval-rag probe --in &lt;jsonl&gt;</span> を実行すると LLM既知性 (AXIS-3) が判定されます。
        </div>
      )}
      {nCert("pending") > 0 && (
        <div className="banner info">
          {/* 2026-11-14: --dry-run は件数を出すだけで書かないので2段の手順で書く。
              この画面はレビューのミラーがあればそちらを読むので、その旨も添える
              (Streamlit 版 stats_app の案内と同じ文面) */}
          認定が未適用の問いが {nCert("pending")} 件あります。
          <span className="mono">uv run rageval-rag certify --in &lt;jsonl&gt; --dry-run</span> で件数を確かめ、
          <span className="mono">--dry-run</span> を外して流し直すと、測り直さずに保存済みの実測だけで書き込まれます。
          この画面はレビューのミラー (<span className="mono">data/reviewed/&lt;データセット&gt;/&lt;ファイル名&gt;</span>)
          があればそちらを読むので、ミラーにも <span className="mono">--in</span> で掛けてください。
        </div>
      )}

      <div className="card">
        <h3>集計区分 × 未知性 マトリクス</h3>
        <p className="caption">
          行は集計区分。おとり・グラフに無い参照は型の札 (否定・網羅 / マルチホップ) を借りているが、
          確かめている力が型と違うので系統の行で数える。セルの数字 = QA件数。ホバーで「LLM未知」と「認定」の内数を表示。
          {inMatrix < kgItems.length &&
            ` 区分か未知性の無い ${kgItems.length - inMatrix} 件は行列に入らない。`}
        </p>
        <Heatmap
          xLabels={xLabels}
          yLabels={yLabels}
          values={values}
          cellTip={(xi, yi, v) => (
            <div>
              {yLabels[yi]} × {xLabels[xi]}: <b>{v}件</b>
              <div>うち LLM未知: {unknownValues[yi][xi]}件</div>
              <div>うち 認定: {certifiedValues[yi][xi]}件</div>
            </div>
          )}
        />
      </div>

      <div className="grid-2">
        <div className="card">
          <h3>区分別の認定</h3>
          <p className="caption">
            認定の関門 (型別表の条件を実測で切った結果)。不認定も捨てずに対照群として残す。
            {nNoBucket > 0 &&
              ` 区分の無い ${nNoBucket} 件 (型の札も供給系統も無い KG 問い) は表に入らない。`}
          </p>
          <Legend keys={certStates.map((s) => ({ label: certName(s), color: certColor(s) }))} />
          {bucketRows.map(({ b, pool }) => (
            <StackRow
              key={b}
              name={labels.kg_eval_bucket_labels[b] ?? b}
              total={pool.length}
              segments={certStates.map((s) => ({
                key: s,
                label: certName(s),
                count: nCert(s, pool),
                color: certColor(s),
              }))}
            />
          ))}
        </div>
        <div className="card">
          <h3>関係の種類 (主札)</h3>
          <p className="caption">
            経路の辺の述語から引き、最も特定的な札を主札とする (明示の札があればそれを優先)。
            既存の知識グラフから作る問いは骨格を依存系の述語に限るので、分類・階層と同一・別名は
            仕組みのうえで0件になる (コーパスの性質ではない)。
          </p>
          <DistBar rows={relRows} total={kgItems.length} />
        </div>
      </div>

      <div className="card">
        <h3>不認定の一覧</h3>
        <p className="caption">
          「KG が要る」を名乗らせない問い。理由は認定の関門が記録したもの。
        </p>
        {uncertified.length === 0 ? (
          <div className="banner ok">不認定の問いはありません。</div>
        ) : (
          <div className="table-wrap">
            <table className="data">
              <thead>
                <tr>
                  <th>QA-ID</th>
                  <th>区分</th>
                  <th>理由</th>
                </tr>
              </thead>
              <tbody>
                {uncertified.map((it) => (
                  <tr key={`${it._source}::${it.qa_id}`}>
                    <td className="mono">{it.qa_id}</td>
                    <td style={{ whiteSpace: "nowrap" }}>{bucketLabel(it, labels)}</td>
                    <td>{it.certification_reason || "—"}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>

      {nProbed > 0 && (
        <div className="card">
          <h3>LLM既知性内訳 (プロービング結果)</h3>
          <p className="caption">「未知」が多いほど、KG-RAG 検証用データとして価値が高い (RAG 無しで答えられないため)。</p>
          <Legend
            keys={["unknown", "known"].map((k) => ({
              label: labels.llm_knowledge_labels[k] ?? k,
              color: LLM_KNOWLEDGE_COLORS[k],
            }))}
          />
          <DistBar
            rows={["unknown", "known"].map((k) => ({
              key: k,
              label: labels.llm_knowledge_labels[k] ?? k,
              count: kgItems.filter((it) => it.llm_knowledge === k).length,
              color: LLM_KNOWLEDGE_COLORS[k],
            }))}
            total={nProbed}
          />
        </div>
      )}

      <div className="card">
        <h3>タグの定義</h3>
        <div className="grid-2">
          <div>
            <h4 style={{ fontSize: 13, margin: "4px 0" }}>集計区分 (クエリ型 + 供給系統)</h4>
            {buckets.map((b) => (
              <p key={b} style={{ fontSize: 12.5, margin: "4px 0" }}>
                <b>{labels.kg_eval_bucket_labels[b] ?? b}</b> — {labels.kg_eval_bucket_descriptions[b]}
              </p>
            ))}
          </div>
          <div>
            <h4 style={{ fontSize: 13, margin: "4px 0" }}>未知性 (AXIS-2)</h4>
            {labels.all_kg_novelty.map((nov) => (
              <p key={nov} style={{ fontSize: 12.5, margin: "4px 0" }}>
                <b>{labels.kg_novelty_labels[nov] ?? nov}</b> — {labels.kg_novelty_descriptions[nov]}
              </p>
            ))}
            <h4 style={{ fontSize: 13, margin: "12px 0 4px" }}>関係の種類</h4>
            {labels.all_kg_relation_categories.map((c) => (
              <p key={c} style={{ fontSize: 12.5, margin: "4px 0" }}>
                <b>{labels.kg_relation_category_labels[c] ?? c}</b> — {labels.kg_relation_category_descriptions[c]}
              </p>
            ))}
          </div>
        </div>
      </div>
    </div>
  );
}
