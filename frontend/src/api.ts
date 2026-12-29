// Purpose: Provide typed fetch wrappers for the TrustFlow API with a 5-second timeout and errors returned as values.
// Inputs: Same-origin /api URLs served by the Vite proxy and JSON response bodies matching docs/api.md.
// Outputs: Discriminated ApiResult values for health, ready, monitor, alerts, and score calls without throwing on failures.
// How to run: Imported by tab components and exercised by tests/api.test.ts via mocked fetch.
// Used by: StatusTab, MonitorTab, AlertsTab, ScoreDemoTab, useResource, and tests/api.test.ts.

// Define the shared timeout in milliseconds so every request uses the same 5-second limit.
const REQUEST_TIMEOUT_MS = 5000;

// Enumerate the structured failure kinds the UI can distinguish without parsing messages.
export type ApiErrorKind = 'unauthorized' | 'timeout' | 'bad-json' | 'http' | 'network';

// Describe one structured API failure returned as a value instead of thrown.
export interface ApiError {
  // Identify which failure branch occurred.
  kind: ApiErrorKind;
  // Give a safe user-facing message with no credentials or server internals.
  message: string;
  // Include the HTTP status when the failure came from an HTTP response.
  status?: number;
}

// Represent success or failure as a discriminated union so callers must handle both.
export type ApiResult<T> = { ok: true; data: T } | { ok: false; error: ApiError };

// Match the exact GET /health response fields from docs/api.md.
export interface HealthResponse {
  // Report service status text such as "ok".
  status: string;
  // Report whether both frozen models are loaded.
  loaded: boolean;
  // Map model keys to display names.
  model_names: Record<string, string>;
  // Map model keys to verified frozen artifact SHA-256 digests.
  hashes: Record<string, string>;
}

// Restrict readiness check values to the three documented status words.
export type ReadinessCheck = 'ok' | 'fail' | 'disabled';

// Match the exact GET /ready response fields from src/api/app.py.
export interface ReadyResponse {
  // Report overall readiness for HTTP 200 versus 503.
  ready: boolean;
  // Report the fixed models, store, and journal check words.
  checks: {
    // Report model registry presence without re-hashing.
    models: ReadinessCheck;
    // Report SQLite write-probe status.
    store: ReadinessCheck;
    // Report optional journal probe status.
    journal: ReadinessCheck;
  };
}

// Match the Model B shadow monitor snapshot fields documented for GET /monitor.
export interface ShadowSnapshot {
  // Report WARMING_UP, LOW, HIGH, or OK.
  status: string;
  // Report the shadow alert share over the rolling window.
  alert_rate: number;
  // Report the shadow baseline alert rate.
  baseline_rate: number;
  // Report how many events are retained in the shadow window.
  window_size: number;
}

// Match one per-model GET /monitor snapshot with its optional Model B shadow object.
export interface MonitorSnapshot {
  // Report WARMING_UP, LOW, HIGH, or OK.
  status: string;
  // Report the flagged share over the rolling window.
  alert_rate: number;
  // Report the DEV-only baseline alert rate.
  baseline_rate: number;
  // Report how many scored events are retained in the window.
  window_size: number;
  // Report whether HIGH recommends fallback (a flag only).
  fallback_recommended: boolean;
  // Include the Model B shadow snapshot when present.
  shadow?: ShadowSnapshot;
}

// Match the GET /monitor mapping with exactly the two supported model keys.
export interface MonitorResponse {
  // Report the Model A logistic monitor snapshot.
  a: MonitorSnapshot;
  // Report the Model B logistic monitor snapshot with shadow data.
  b: MonitorSnapshot;
}

// Match one GET /alerts row with only the five stored aggregate fields.
export interface AlertItem {
  // Identify the stored scored_event row.
  id: number;
  // Identify which model scored the event.
  model: string;
  // Report the UTC scoring timestamp string.
  scored_at: string;
  // Report the frozen model score.
  score: number;
  // Report the HOLD or VERIFY alert tier.
  tier: string;
}

// Match one descriptive SHAP reason entry returned by POST /score.
export interface ReasonItem {
  // Name the model feature selected by SHAP ranking.
  feature: string;
  // Report the signed SHAP contribution value.
  shap_value: number;
  // Report the descriptive non-causal reason text.
  reason: string;
}

// Match the Model B shadow watchdog object returned by POST /score.
export interface WatchdogResponse {
  // Report the frozen IF anomaly score.
  score: number;
  // Report whether the IF score cleared the fixed cut.
  would_alert: boolean;
  // Report that the watchdog is shadow-only.
  mode: string;
}

// Match the POST /score response fields from docs/api.md.
export interface ScoreResponse {
  // Report the frozen model probability.
  score: number;
  // Report the frozen decision threshold.
  threshold: number;
  // Report whether score cleared the threshold.
  flagged: boolean;
  // Report the fixed-cut HOLD, VERIFY, or ALLOW tier.
  tier: string;
  // Report up to three descriptive SHAP reason entries.
  top3_reasons: ReasonItem[];
  // Include the Model B shadow watchdog object only when returned.
  watchdog?: WatchdogResponse;
}

// Match the strict POST /score request body with model plus six event fields.
export interface ScoreRequest {
  // Select Model A or Model B.
  model: 'a' | 'b';
  // Supply a non-negative integer step.
  step: number;
  // Supply a non-negative monotonically increasing event sequence.
  event_sequence: number;
  // Supply a non-empty sender account id.
  nameOrig: string;
  // Supply a non-empty recipient account id.
  nameDest: string;
  // Supply one of the five supported transaction types.
  type: string;
  // Supply a finite non-negative amount.
  amount: number;
}

// Perform one proxied JSON request and map every failure mode into an ApiResult value.
async function request<T>(path: string, init?: RequestInit): Promise<ApiResult<T>> {
  // Create an AbortController so the timeout can cancel a hanging request.
  const controller = new AbortController();
  // Track whether our timeout triggered the abort versus an unrelated fetch failure.
  let timedOut = false;
  // Start the 5-second timer that aborts the request when it fires.
  const timer = setTimeout(() => {
    // Mark the abort as a timeout before cancelling fetch.
    timedOut = true;
    // Cancel the in-flight fetch so the promise settles promptly.
    controller.abort();
  }, REQUEST_TIMEOUT_MS);
  // Wrap fetch and parsing so no exception escapes this wrapper.
  try {
    // Send the request to the same-origin proxy path with the timeout signal attached.
    const response = await fetch(path, { ...init, signal: controller.signal });
    // Map a 401 into a dedicated unauthorized error value before reading the body.
    if (response.status === 401) {
      // Return the unauthorized error value with a static safe message.
      return {
        // Signal failure through the result union.
        ok: false,
        // Describe the authentication failure without referencing credentials.
        error: { kind: 'unauthorized', status: 401, message: 'Unauthorized (401). The local proxy could not authenticate the request.' },
      };
    }
    // Map every other non-2xx status into a generic HTTP error value.
    if (!response.ok) {
      // Return the HTTP error value carrying the status code.
      return {
        // Signal failure through the result union.
        ok: false,
        // Avoid exposing raw server bodies or internals in the UI.
        error: { kind: 'http', status: response.status, message: `Request failed with HTTP ${response.status}.` },
      };
    }
    // Parse the successful response body as JSON inside its own error boundary.
    try {
      // Await the parsed JSON value and trust the declared generic type from documented responses.
      const data = (await response.json()) as T;
      // Return the successful parsed payload.
      return { ok: true, data };
    } catch {
      // Map malformed or empty JSON bodies into a bad-json error value.
      return {
        // Signal failure through the result union.
        ok: false,
        // Keep the message generic and safe for display.
        error: { kind: 'bad-json', message: 'The API returned invalid JSON.' },
      };
    }
  } catch {
    // Classify our own timeout abort as a timeout error value.
    if (timedOut) {
      // Return the timeout value with the fixed 5-second wording.
      return {
        // Signal failure through the result union.
        ok: false,
        // State the configured timeout duration for the user.
        error: { kind: 'timeout', message: 'Request timed out after 5 seconds.' },
      };
    }
    // Treat all other fetch rejections as network errors instead of throwing.
    return {
      // Signal failure through the result union.
      ok: false,
      // Point the operator at the local proxy without leaking details.
      error: { kind: 'network', message: 'Network error. Check that the local API and Vite proxy are running.' },
    };
  } finally {
    // Always clear the timeout timer so settled requests do not keep it alive.
    clearTimeout(timer);
  }
}

// Fetch GET /health metadata through the proxy.
export function getHealth(): Promise<ApiResult<HealthResponse>> {
  // Delegate to the shared request helper for the health path.
  return request<HealthResponse>('/api/health');
}

// Fetch GET /ready readiness checks through the proxy.
export function getReady(): Promise<ApiResult<ReadyResponse>> {
  // Delegate to the shared request helper for the readiness path.
  return request<ReadyResponse>('/api/ready');
}

// Fetch GET /monitor per-model rolling monitor snapshots through the proxy.
export function getMonitor(): Promise<ApiResult<MonitorResponse>> {
  // Delegate to the shared request helper for the monitor path.
  return request<MonitorResponse>('/api/monitor');
}

// Fetch GET /alerts newest-first flagged rows with the requested limit.
export function getAlerts(limit = 50): Promise<ApiResult<AlertItem[]>> {
  // Encode the limit as a query parameter so the API caps and validates it server-side.
  return request<AlertItem[]>(`/api/alerts?limit=${encodeURIComponent(String(limit))}`);
}

// Post one demo event to POST /score through the proxy.
export function scoreEvent(payload: ScoreRequest): Promise<ApiResult<ScoreResponse>> {
  // Send JSON with the expected content type so FastAPI parses the body.
  return request<ScoreResponse>('/api/score', {
    // Use POST for the scoring endpoint.
    method: 'POST',
    // Declare a JSON request body.
    headers: { 'Content-Type': 'application/json' },
    // Serialize the strict model-plus-event payload.
    body: JSON.stringify(payload),
  });
}
