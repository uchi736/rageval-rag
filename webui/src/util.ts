import type { Labels, QAItem, ReviewStatus } from "./types";

export function isKg(item: QAItem): boolean {
  return item.kg_query_type != null || item.kg_novelty != null;
}

// ---- KG-PoC の派生欄の表示名 (2026-11-13) ----
// 区分・状態・札の判定は配信側 (webapi/service.kg_derived_fields) が済ませている。
// ここは表示名を引くだけで、判定の論理は持たない。

/** 関係の種類が札なしの行を分布で数えるときの鍵。 */
export const NO_RELATION_CATEGORY = "__none__";

/** 集計区分の表示名。区分の無い (一般系統の) 問いは "—"。 */
export function bucketLabel(item: QAItem, labels: Labels): string {
  const b = item.kg_eval_bucket;
  return b == null ? "—" : labels.kg_eval_bucket_labels[b] ?? b;
}

/** 区分が型の札と違う (おとり・グラフに無い参照) とき、借りている型の表示名。 */
export function borrowedTypeLabel(item: QAItem, labels: Labels): string | null {
  const qt = item.kg_query_type;
  if (qt == null || item.kg_eval_bucket == null || item.kg_eval_bucket === qt) return null;
  return labels.kg_query_type_labels[qt] ?? qt;
}

export function certLabel(item: QAItem, labels: Labels): string {
  const s = item.certification_state;
  return labels.certification_state_labels[s] ?? s ?? "—";
}

export function relationCategoryLabel(cat: string | null | undefined, labels: Labels): string {
  return cat == null ? "札なし" : labels.kg_relation_category_labels[cat] ?? cat;
}

export function corpusLabel(item: QAItem, labels: Labels): string {
  const c = item.corpus;
  return c == null ? "未設定" : labels.corpus_labels[c] ?? c;
}

/** 行の一意識別子。同一 qa_id が複数ファイル (.enriched / .rag_verified 等) に
    現れても衝突しないよう、元ファイル名と組にする。 */
export function itemKey(item: QAItem): string {
  return `${item._source}::${item.qa_id}`;
}

export function pct(n: number, digits = 0): string {
  return `${(n * 100).toFixed(digits)}%`;
}

export function fmtScore(v: number | null | undefined, digits = 1): string {
  return v == null ? "—" : v.toFixed(digits);
}

export function statusCounts(items: QAItem[]): Record<ReviewStatus, number> {
  const out: Record<ReviewStatus, number> = { pending: 0, accepted: 0, edited: 0, rejected: 0 };
  for (const it of items) out[it.review_status] = (out[it.review_status] ?? 0) + 1;
  return out;
}

/** 値ごとの件数を数える。null/undefined は除外。 */
export function countBy<T>(items: T[], key: (t: T) => string | null | undefined): Map<string, number> {
  const m = new Map<string, number>();
  for (const it of items) {
    const k = key(it);
    if (k == null) continue;
    m.set(k, (m.get(k) ?? 0) + 1);
  }
  return m;
}

export function truncate(s: string, n: number): string {
  return s.length > n ? s.slice(0, n) + "…" : s;
}
