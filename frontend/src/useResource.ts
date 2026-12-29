// Purpose: Provide a small React hook that runs an API wrapper and exposes loading, error, and success states with retry.
// Inputs: A stable loader function returning Promise<ApiResult<T>> and a reload trigger.
// Outputs: ResourceState<T> plus a reload callback for tab-level refresh buttons and retry controls.
// How to run: Imported by StatusTab, MonitorTab, and AlertsTab; exercised indirectly through component rendering.
// Used by: StatusTab.tsx, MonitorTab.tsx, and AlertsTab.tsx.
// Import React hooks for async state, effect execution, and stable reload callbacks.
import { useCallback, useEffect, useState } from 'react';
// Import the result and error types returned by the API wrappers.
import type { ApiError, ApiResult } from './api';

// Model the three visible loading, error, and success states for one resource.
export type ResourceState<T> =
  // Show loading before the first result or during a retry.
  | { status: 'loading' }
  // Show a mapped API error with retry support.
  | { status: 'error'; error: ApiError }
  // Show the successful payload.
  | { status: 'success'; data: T };

// Load one API resource on mount and whenever reload is called.
export function useResource<T>(load: () => Promise<ApiResult<T>>): { state: ResourceState<T>; reload: () => void } {
  // Start in loading state until the first promise settles.
  const [state, setState] = useState<ResourceState<T>>({ status: 'loading' });
  // Track manual reload attempts so the effect reruns on Refresh or Retry.
  const [attempt, setAttempt] = useState(0);
  // Run the loader whenever the stable loader function or attempt counter changes.
  useEffect(() => {
    // Track whether this effect is still mounted before applying async results.
    let active = true;
    // Reset to loading so retries show the loading state immediately.
    setState({ status: 'loading' });
    // Invoke the loader and handle the result value when it arrives.
    void load().then((result) => {
      // Ignore late results after unmount or a newer effect run.
      if (!active) return;
      // Map an ok result into the success state.
      if (result.ok) {
        // Store the parsed response payload.
        setState({ status: 'success', data: result.data });
      } else {
        // Map a failure result into the error state.
        setState({ status: 'error', error: result.error });
      }
    });
    // Mark this effect inactive on cleanup to prevent stale state updates.
    return () => {
      // Prevent late promise resolution from updating unmounted state.
      active = false;
    };
  }, [load, attempt]);
  // Provide a stable reload callback that increments the attempt counter.
  const reload = useCallback(() => {
    // Trigger a fresh effect run for the current loader.
    setAttempt((value) => value + 1);
  }, []);
  // Return the current state and the manual reload callback.
  return { state, reload };
}
