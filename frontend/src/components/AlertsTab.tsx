// Purpose: Render the Alerts tab table with id, model, scored_at, score, tier, and tier counts from GET /alerts.
// Inputs: getAlerts(50) API wrapper loaded through useResource; rows contain only the five stored fields.
// Outputs: Monochrome alert table, HOLD/VERIFY counts, and loading, empty, and error states with no reasons column.
// How to run: Rendered by App.tsx when the Alerts tab is selected; data comes from the Vite /api proxy.
// Used by: App.tsx and the local dashboard UI.
// Import the alerts API wrapper for /alerts requests.
import { getAlerts } from '../api';
// Import the alert row type so table rendering stays aligned with docs/api.md.
import type { AlertItem } from '../api';
// Import the shared score formatter for monospace score cells.
import { formatScore } from '../format';
// Import the async resource hook for loading, error, and success states.
import { useResource } from '../useResource';
// Import the monochrome tier badge for the tier column.
import { TierBadge } from './TierBadge';
// Import shared loading, empty, and error state views.
import { EmptyState, ErrorState, LoadingState } from './StateViews';

// Keep the alerts loader at module scope so useResource receives a stable function reference.
function loadAlerts() {
  // Request the default 50 newest flagged alerts from the API.
  return getAlerts(50);
}

// Render the Alerts tab with counts above the table and explicit states for every request outcome.
export function AlertsTab() {
  // Load /alerts and expose its state plus reload callback.
  const { state, reload } = useResource(loadAlerts);
  // Read the alert rows only after a successful response.
  const alerts: AlertItem[] = state.status === 'success' ? state.data ?? [] : [];
  // Count HOLD rows for the tier summary.
  const holdCount = alerts.filter((alert) => alert.tier === 'HOLD').length;
  // Count VERIFY rows for the tier summary.
  const verifyCount = alerts.filter((alert) => alert.tier === 'VERIFY').length;
  // Render the alerts section with header and content states.
  return (
    // Section wrapper for tab spacing and semantics.
    <section className="tab-panel" aria-label="Alerts">
      {/* Header row with title and refresh action. */}
      <div className="panel-header">
        {/* Name the tab section. */}
        <h2>Alerts</h2>
        {/* Refresh the alerts request without reloading the page. */}
        <button type="button" className="button" onClick={reload}>Refresh</button>
      </div>
      {/* Show loading while /alerts is in flight. */}
      {state.status === 'loading' ? <LoadingState label="Loading alerts..." /> : null}
      {/* Show mapped error with retry when /alerts fails. */}
      {state.status === 'error' ? <ErrorState message={`Alerts request failed: ${state.error.message}`} onRetry={reload} /> : null}
      {/* Render counts and table/empty state only after a successful response. */}
      {state.status === 'success' ? (
        // Panel wraps the summary, note, and table.
        <div className="panel">
          {/* Tier counts summarize the rows returned by the bounded query. */}
          <div className="counts" aria-label="Tier counts">
            {/* Show the HOLD count in monospace. */}
            <span>HOLD <span className="mono">{holdCount}</span></span>
            {/* Show the VERIFY count in monospace. */}
            <span>VERIFY <span className="mono">{verifyCount}</span></span>
            {/* Show the total returned row count in monospace. */}
            <span>Total <span className="mono">{alerts.length}</span></span>
          </div>
          {/* State that the API stores no reason text for alerts. */}
          <p className="muted note">The API stores no reason text, so alerts have no reasons column.</p>
          {/* Show an empty state when no flagged alerts are returned. */}
          {alerts.length === 0 ? <EmptyState label="No flagged alerts reported." /> : (
            // Horizontal scroll wrapper keeps the table usable on narrow screens.
            <div className="table-wrap">
              {/* Alert table renders only the five stored fields. */}
              <table>
                {/* Header row names the five exact API fields. */}
                <thead>
                  {/* Column headers matching id, model, scored_at, score, tier. */}
                  <tr><th>id</th><th>model</th><th>scored_at</th><th>score</th><th>tier</th></tr>
                </thead>
                {/* Body renders newest-first rows as returned by the API. */}
                <tbody>
                  {/* Map each stored alert to a table row. */}
                  {alerts.map((alert) => (
                    // Use the stored row id as the stable React key.
                    <tr key={alert.id}>
                      {/* Row id in monospace. */}
                      <td className="mono">{alert.id}</td>
                      {/* Model key that scored the event. */}
                      <td>{alert.model}</td>
                      {/* UTC scoring timestamp in monospace. */}
                      <td className="mono">{alert.scored_at}</td>
                      {/* Score formatted to four decimals in monospace. */}
                      <td className="mono">{formatScore(alert.score)}</td>
                      {/* Tier rendered with its monochrome badge style. */}
                      <td><TierBadge tier={alert.tier} /></td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>
      ) : null}
    </section>
  );
}
