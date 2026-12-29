// Purpose: Verify tier badge mapping and rendered class names for HOLD, VERIFY, and ALLOW.
// Inputs: The TierBadge component and tierClassName helper from src/components/TierBadge.tsx.
// Outputs: Pass/fail assertions for monochrome tier styling hooks and rendered labels.
// How to run: Run `npm test` from frontend/, or `npx vitest run tests/tierBadge.test.tsx`.
// Used by: the frontend test suite and the GREEN verification for tier styling.
// Import Vitest assertions for the badge mapping tests.
import { describe, expect, it } from 'vitest';
// Render the badge to static HTML so the mapping is checked without a DOM environment.
import { renderToStaticMarkup } from 'react-dom/server';
// Import the component and pure mapping helper under test.
import { TierBadge, tierClassName } from '../src/components/TierBadge';

// Group badge mapping checks in one suite.
describe('TierBadge', () => {
  // Verify each API tier maps to its dedicated monochrome styling class.
  it('maps HOLD, VERIFY, and ALLOW to distinct classes', () => {
    // HOLD must map to the white-filled class.
    expect(tierClassName('HOLD')).toBe('tier tier-hold');
    // VERIFY must map to the white-outline class.
    expect(tierClassName('VERIFY')).toBe('tier tier-verify');
    // ALLOW must map to the grey-text class.
    expect(tierClassName('ALLOW')).toBe('tier tier-allow');
    // Lowercase input is normalized for robustness.
    expect(tierClassName('hold')).toBe('tier tier-hold');
    // Unknown tiers get a neutral fallback class instead of crashing.
    expect(tierClassName('OTHER')).toBe('tier tier-unknown');
  });

  // Verify the rendered badge carries both its class and normalized label.
  it('renders the tier label with the mapped class', () => {
    // Render HOLD and check the class and text appear in the markup.
    expect(renderToStaticMarkup(<TierBadge tier="HOLD" />)).toContain('class="tier tier-hold">HOLD</span>');
    // Render VERIFY and check the class and text appear in the markup.
    expect(renderToStaticMarkup(<TierBadge tier="VERIFY" />)).toContain('class="tier tier-verify">VERIFY</span>');
    // Render ALLOW and check the class and text appear in the markup.
    expect(renderToStaticMarkup(<TierBadge tier="ALLOW" />)).toContain('class="tier tier-allow">ALLOW</span>');
    // Lowercase tier input is normalized in both class and visible label.
    expect(renderToStaticMarkup(<TierBadge tier="hold" />)).toContain('class="tier tier-hold">HOLD</span>');
  });
});
