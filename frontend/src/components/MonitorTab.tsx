// Purpose: Render the Monitor tab with per-model rolling alert-volume snapshots and the Model B shadow snapshot.
// Inputs: getMonitor API wrapper loaded through useResource and formatted rate values.
// Outputs: Model A and Model B panels with status, alert_rate, baseline_rate, window_size, fallback_recommended, and shadow data.
// How to run: Rendered by App.tsx when the Monitor tab is selected; data comes from the Vite /api proxy.
// Used by: App.tsx and the local dashboard UI.
// Import the monitor API wrapper for /monitor requests.
import { getMonitor } from '../api';
// Import the monitor snapshot types so rendering stays aligned with docs/api.md.
import type { MonitorSnapshot, ShadowSnapshot } from '../api';
// Import the shared rate formatter for monospace numeric display.
import { formatRate } from '../format';
// Import the async resource hook for loading, error, and success states.
import { useResource } from '../useResource';
// Import shared loading, empty, and error state views.
import { EmptyState, ErrorState, LoadingState } from './StateViews';

// Render the Model B shadow snapshot fields without any fallback recommendation.
function ShadowBody({ shadow }: { shadow: ShadowSnapshot }) {
  // Render the four documented shadow fields in a definition list.
  return (
    // Shadow sub-panel uses a muted heading and thin border from CSS.
    <div className="meta-section shadow-section">
      {/* Explain that shadow data never changes fallback recommendations. */}
      <h4>Shadow watchdog</h4>
      {/* List the four shadow monitor fields. */}
      <dl className="meta-list">
        {/* Report the shadow monitor status word. */}
        <div className="meta-row"><dt>Status</dt><dd className="mono">{shadow.status}</dd></div>
        {/* Report the shadow alert rate as a percentage. */}
        <div className="meta-row"><dt>Alert rate</dt><dd className="mono">{formatRate(shadow.alert_rate)}</dd></div>
        {/* Report the shadow baseline rate as a percentage. */}
        <div className="meta-row"><dt>Baseline rate</dt><dd className="mono">{formatRate(shadow.baseline_rate)}</dd></div>
        {/* Report how many events are retained in the shadow window. */}
        <div className="meta-row"><dt>Window size</dt><dd className="mono">{shadow.window_size}</dd></div>
      </dl>
    </div>
  );
}

// Render one model monitor snapshot panel with its optional shadow section.
function MonitorCard({ modelKey, snapshot }: { modelKey: string; snapshot: MonitorSnapshot }) {
  // Render the five logistic monitor fields plus the optional shadow snapshot.
  return (
    // Article panel per model keeps Model A and Model B visually separate.
    <article className="panel">
      {/* Identify which model this snapshot belongs to. */}
      <h3>Model {modelKey.toUpperCase()}</h3>
      {/* List the five documented logistic monitor fields. */}
      <dl className="meta-list">
        {/* Report the rolling monitor status word. */}
        <div className="meta-row"><dt>Status</dt><dd className="mono">{snapshot.status}</dd></div>
        {/* Report the flagged share over the retained window. */}
        <div className="meta-row"><dt>Alert rate</dt><dd className="mono">{formatRate(snapshot.alert_rate)}</dd></div>
        {/* Report the DEV-only baseline alert rate. */}
        <div className="meta-row"><dt>Baseline rate</dt><dd className="mono">{formatRate(snapshot.baseline_rate)}</dd></div>
        {/* Report how many scored events are retained. */}
        <div className="meta-row"><dt>Window size</dt><dd className="mono">{snapshot.window_size}</dd></div>
        {/* Report the HIGH-only fallback flag as yes or no. */}
        <div className="meta-row"><dt>Fallback recommended</dt><dd className="mono">{snapshot.fallback_recommended ? 'yes' : 'no'}</dd></div>
      </dl>
      {/* Render the Model B shadow snapshot only when the API includes it. */}
      {snapshot.shadow ? <ShadowBody shadow={snapshot.shadow} /> : null}
    </article>
  );
}

// Render the Monitor tab and handle loading, error, empty, and success states.
export function MonitorTab() {
  // Load /monitor and expose its state plus reload callback.
  const { state, reload } = useResource(getMonitor);
  // Convert response entries only after a successful response.
  const entries = state.status === 'success' ? Object.entries(state.data ?? {}) : [];
  // Render the monitor section with header and content states.
  return (
    // Section wrapper for tab spacing and semantics.
    <section className="tab-panel" aria-label="Monitor">
      {/* Header row with title and refresh action. */}
      <div className="panel-header">
        {/* Name the tab section. */}
        <h2>Monitor</h2>
        {/* Refresh the monitor request without reloading the page. */}
        <button type="button" className="button" onClick={reload}>Refresh</button>
      </div>
      {/* Show loading while /monitor is in flight. */}
      {state.status === 'loading' ? <LoadingState label="Loading monitor snapshots..." /> : null}
      {/* Show mapped error with retry when /monitor fails. */}
      {state.status === 'error' ? <ErrorState message={`Monitor request failed: ${state.error.message}`} onRetry={reload} /> : null}
      {/* Show an empty state when the successful response has no model entries. */}
      {state.status === 'success' && entries.length === 0 ? <EmptyState label="No monitor snapshots reported." /> : null}
      {/* Render one panel per model when snapshots exist. */}
      {state.status === 'success' && entries.length > 0 ? (
        // Two-column grid mirrors the Status tab layout.
        <div className="grid-two">
          {/* Map model keys to monitor panels. */}
          {entries.map(([modelKey, snapshot]) => (
            // Use the model key as the stable React key.
            <MonitorCard key={modelKey} modelKey={modelKey} snapshot={snapshot} />
          ))}
        </div>
      ) : null}
    </section>
  );
}
