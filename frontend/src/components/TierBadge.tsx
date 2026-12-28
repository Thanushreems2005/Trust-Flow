// Purpose: Map TrustFlow tiers to monochrome badge classes and render the tier label.
// Inputs: A tier string from /score or /alerts such as HOLD, VERIFY, or ALLOW.
// Outputs: tierClassName helper plus a TierBadge span using tier-hold, tier-verify, or tier-allow styling.
// How to run: Imported by AlertsTab and ScoreDemoTab; tested by tests/tierBadge.test.tsx.
// Used by: AlertsTab.tsx, ScoreDemoTab.tsx, and tests/tierBadge.test.tsx.

// Map any tier string to the CSS classes that implement its monochrome treatment.
export function tierClassName(tier: string): string {
  // Normalize case and whitespace so API casing never breaks styling.
  const normalized = String(tier).trim().toUpperCase();
  // HOLD is a white-filled badge.
  if (normalized === 'HOLD') return 'tier tier-hold';
  // VERIFY is a white-outline badge.
  if (normalized === 'VERIFY') return 'tier tier-verify';
  // ALLOW is a grey-text badge.
  if (normalized === 'ALLOW') return 'tier tier-allow';
  // Unknown values fall back to a neutral outlined badge.
  return 'tier tier-unknown';
}

// Render the normalized tier label with its mapped monochrome class.
export function TierBadge({ tier }: { tier: string }) {
  // Normalize the visible label so it matches the class mapping.
  const normalized = String(tier).trim().toUpperCase();
  // Return a span whose class carries the tier style and whose text is the tier label.
  return <span className={tierClassName(normalized)}>{normalized}</span>;
}
