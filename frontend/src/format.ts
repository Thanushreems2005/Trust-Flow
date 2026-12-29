// Purpose: Format rates and scores for monospace numeric display in dashboard panels and tables.
// Inputs: Numeric values returned by /monitor, /alerts, and /score.
// Outputs: Fixed-precision strings without locale-dependent grouping or colour.
// How to run: Imported by MonitorTab, AlertsTab, and ScoreDemoTab.
// Used by: MonitorTab.tsx, AlertsTab.tsx, and ScoreDemoTab.tsx.

// Format a rate in [0, 1] as a two-decimal percentage for monitor values.
export function formatRate(rate: number): string {
  // Guard against non-finite values from unexpected responses.
  if (!Number.isFinite(rate)) return 'n/a';
  // Multiply by 100 and fix two decimals for stable monospace alignment.
  return `${(rate * 100).toFixed(2)}%`;
}

// Format a model score as a four-decimal number for tables and demo results.
export function formatScore(score: number): string {
  // Guard against non-finite values from unexpected responses.
  if (!Number.isFinite(score)) return 'n/a';
  // Fix four decimals to keep scores aligned in monospace cells.
  return score.toFixed(4);
}
