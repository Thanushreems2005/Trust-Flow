// Purpose: Provide shared loading, empty, and error state views used by every dashboard tab.
// Inputs: A label or error message plus an optional retry callback.
// Outputs: Accessible monochrome state blocks with consistent markup and classes.
// How to run: Imported by the four tab components; rendered by App.tsx.
// Used by: StatusTab.tsx, MonitorTab.tsx, AlertsTab.tsx, and ScoreDemoTab.tsx.

// Show a status message while one resource is loading.
export function LoadingState({ label }: { label: string }) {
  // Use role=status so assistive tech announces loading updates.
  return <p className="state state-loading" role="status">{label}</p>;
}

// Show an informational empty state when a successful response has no rows or metadata.
export function EmptyState({ label }: { label: string }) {
  // Use a muted bordered block so empty data is visually distinct from errors.
  return <p className="state state-empty">{label}</p>;
}

// Show an error message with an optional retry button.
export function ErrorState({ message, onRetry }: { message: string; onRetry?: () => void }) {
  // Use role=alert so failures are announced promptly.
  return (
    // Container holds the message and optional retry action side by side.
    <div className="state state-error" role="alert">
      {/* Display the mapped error message without stack traces or credentials. */}
      <p>{message}</p>
      {/* Render the retry button only when the caller supplies a reload callback. */}
      {onRetry ? (
        // Retry re-runs the loader through the caller's reload callback.
        <button type="button" className="button" onClick={onRetry}>Retry</button>
      ) : null}
    </div>
  );
}
