// Purpose: Render the Status tab with GET /health and GET /ready data and loading, empty, and error states.
// Inputs: getHealth and getReady API wrappers loaded through useResource.
// Outputs: Two panels showing model metadata, frozen hashes, and readiness checks with Refresh/Retry controls.
// How to run: Rendered by App.tsx when the Status tab is selected; data comes from the Vite /api proxy.
// Used by: App.tsx and the local dashboard UI.
// Import the two status API wrappers for health and readiness requests.
import { getHealth, getReady } from '../api';
// Import response types so panel helpers stay strictly typed.
import type { HealthResponse, ReadyResponse } from '../api';
// Import the shared async state hook for loading, error, and success handling.
import { useResource } from '../useResource';
// Import shared state views so every tab uses consistent loading, empty, and error presentation.
import { EmptyState, ErrorState, LoadingState } from './StateViews';

// Render health metadata or an empty state when the API reports no model data.
function HealthBody({ health }: { health: HealthResponse }) {
  // Convert model names into entries for ordered list rendering.
  const models = Object.entries(health.model_names ?? {});
  // Convert hashes into entries for ordered list rendering.
  const hashes = Object.entries(health.hashes ?? {});
  // Show an empty state when both metadata maps are empty.
  if (models.length === 0 && hashes.length === 0) {
    // Explain that the health response carried no model metadata.
    return <EmptyState label="No health metadata reported." />;
  }
  // Render the health status, loaded flag, model names, and verified hashes.
  return (
    // Group the metadata rows for consistent spacing.
    <div>
      {/* Show top-level status and loaded fields from /health. */}
      <dl className="meta-list">
        {/* Display the service status string. */}
        <div className="meta-row"><dt>Status</dt><dd className="mono">{health.status}</dd></div>
        {/* Display whether the frozen models reported loaded=true. */}
        <div className="meta-row"><dt>Loaded</dt><dd className="mono">{health.loaded ? 'yes' : 'no'}</dd></div>
      </dl>
      {/* Show model names only when the response includes them. */}
      {models.length > 0 ? (
        // Section listing model keys and display names.
        <div className="meta-section">
          {/* Label the model list. */}
          <h4>Model names</h4>
          {/* Render one row per model key. */}
          <dl className="meta-list">
            {/* Map each model key to a label/value row. */}
            {models.map(([key, name]) => (
              // Use the model key as the stable React key.
              <div className="meta-row" key={key}><dt className="mono">{key}</dt><dd>{name}</dd></div>
            ))}
          </dl>
        </div>
      ) : null}
      {/* Show frozen hashes only when the response includes them. */}
      {hashes.length > 0 ? (
        // Section listing model keys and verified SHA-256 digests.
        <div className="meta-section">
          {/* Label the hash list. */}
          <h4>Verified hashes</h4>
          {/* Render one row per hash key. */}
          <dl className="meta-list">
            {/* Map each hash key to a monospace label/value row. */}
            {hashes.map(([key, hash]) => (
              // Use the hash key as the stable React key.
              <div className="meta-row" key={key}><dt className="mono">{key}</dt><dd className="mono hash-value">{hash}</dd></div>
            ))}
          </dl>
        </div>
      ) : null}
    </div>
  );
}

// Render readiness checks or an empty state when no checks are present.
function ReadyBody({ ready }: { ready: ReadyResponse }) {
  // Convert the fixed checks object into entries for rendering.
  const checks = Object.entries(ready.checks ?? {});
  // Show an empty state when the checks object has no entries.
  if (checks.length === 0) {
    // Explain that the readiness response carried no checks.
    return <EmptyState label="No readiness checks reported." />;
  }
  // Render the overall readiness flag and each check word.
  return (
    // Group the readiness rows for consistent spacing.
    <div>
      {/* Show the overall ready boolean as a monochrome pill. */}
      <dl className="meta-list">
        {/* Map true/false to yes/no and choose the matching monochrome pill class. */}
        <div className="meta-row"><dt>Ready</dt><dd><span className={ready.ready ? 'status-pill status-ready' : 'status-pill status-not-ready'}>{ready.ready ? 'YES' : 'NO'}</span></dd></div>
      </dl>
      {/* List each check name and its ok, fail, or disabled word. */}
      <div className="meta-section">
        {/* Label the checks list. */}
        <h4>Checks</h4>
        {/* Render one row per readiness check. */}
        <dl className="meta-list">
          {/* Map each check name and word into a row. */}
          {checks.map(([name, value]) => (
            // Use the check name as the stable React key.
            <div className="meta-row" key={name}><dt>{name}</dt><dd className="mono">{value}</dd></div>
          ))}
        </dl>
      </div>
    </div>
  );
}

// Render the Status tab with independent health and readiness panels.
export function StatusTab() {
  // Load /health and expose its loading, error, and success states.
  const health = useResource(getHealth);
  // Load /ready and expose its loading, error, and success states.
  const ready = useResource(getReady);
  // Reload both resources when the user requests fresh status data.
  const refreshBoth = () => {
    // Reload the health request.
    health.reload();
    // Reload the readiness request.
    ready.reload();
  };
  // Render the two-panel status layout.
  return (
    // Section wrapper for tab spacing and semantics.
    <section className="tab-panel" aria-label="Status">
      {/* Header row with title and shared refresh action. */}
      <div className="panel-header">
        {/* Name the tab section. */}
        <h2>Status</h2>
        {/* Refresh both API calls without reloading the page. */}
        <button type="button" className="button" onClick={refreshBoth}>Refresh</button>
      </div>
      {/* Two-column grid for health and readiness panels. */}
      <div className="grid-two">
        {/* Health panel renders loading, error, or metadata. */}
        <article className="panel">
          {/* Label the health panel. */}
          <h3>Health</h3>
          {/* Show loading while /health is in flight. */}
          {health.state.status === 'loading' ? <LoadingState label="Loading health..." /> : null}
          {/* Show mapped error with a health-only retry action. */}
          {health.state.status === 'error' ? <ErrorState message={`Health request failed: ${health.state.error.message}`} onRetry={health.reload} /> : null}
          {/* Show health metadata once loaded successfully. */}
          {health.state.status === 'success' ? <HealthBody health={health.state.data} /> : null}
        </article>
        {/* Readiness panel renders loading, error, or check statuses. */}
        <article className="panel">
          {/* Label the readiness panel. */}
          <h3>Readiness</h3>
          {/* Show loading while /ready is in flight. */}
          {ready.state.status === 'loading' ? <LoadingState label="Loading readiness..." /> : null}
          {/* Show mapped error with a readiness-only retry action. */}
          {ready.state.status === 'error' ? <ErrorState message={`Readiness request failed: ${ready.state.error.message}`} onRetry={ready.reload} /> : null}
          {/* Show readiness checks once loaded successfully. */}
          {ready.state.status === 'success' ? <ReadyBody ready={ready.state.data} /> : null}
        </article>
      </div>
    </section>
  );
}
