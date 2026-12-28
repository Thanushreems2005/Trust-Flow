// Purpose: Verify the frontend API wrappers return typed results for success, 401, timeout, bad JSON, HTTP, and network failures.
// Inputs: Vitest fake timers and a mocked global fetch; no real server or key is contacted.
// Outputs: Pass/fail assertions for src/api.ts result-union behavior and 5-second timeout handling.
// How to run: Run `npm test` from frontend/, or `npx vitest run tests/api.test.ts`.
// Used by: the frontend test suite and the GREEN verification for the API layer.
// Import Vitest hooks and assertions for mocked-fetch API tests.
import { afterEach, describe, expect, it, vi } from 'vitest';
// Import the wrappers under test so every endpoint helper is exercised through the shared request path.
import { getAlerts, getHealth, getMonitor, getReady, scoreEvent } from '../src/api';

// Build a minimal Response-like stub so wrapper tests never touch a real network socket.
function mockResponse(body: unknown, init: { ok?: boolean; status?: number } = {}): Response {
  // Default to a successful 200 response unless a test overrides it.
  const ok = init.ok ?? true;
  // Pair the status with the ok flag so non-2xx cases look like real fetch responses.
  const status = init.status ?? (ok ? 200 : 500);
  // Return only the fields the wrappers read, cast to the DOM Response type.
  return {
    // Expose the HTTP success flag checked by the wrapper.
    ok,
    // Expose the HTTP status used for 401 and generic HTTP errors.
    status,
    // Parse the supplied body so bad-JSON tests can reject inside json().
    json: async () => body,
  } as unknown as Response;
}

// Restore mocked globals and real timers after each test so cases stay isolated.
afterEach(() => {
  // Remove any fetch stub installed by the current test.
  vi.unstubAllGlobals();
  // Restore real timeout behavior after fake-timer tests.
  vi.useRealTimers();
});

// Group all API wrapper behavior checks in one suite.
describe('api wrappers', () => {
  // Verify a successful health response is returned as a value result.
  it('returns parsed data on success', async () => {
    // Create the exact /health payload shape documented in docs/api.md.
    const health = {
      // Report the service status field.
      status: 'ok',
      // Report that both frozen models are loaded.
      loaded: true,
      // Map model keys to display names.
      model_names: { a: 'Model A XGBoost', b: 'Model B logistic' },
      // Map model keys to frozen SHA-256 digests.
      hashes: { a: 'aaa', b: 'bbb', b_if: 'ccc' },
    };
    // Stub fetch to return the health payload.
    const fetchMock = vi.fn(async () => mockResponse(health));
    // Install the fetch stub globally for the wrapper call.
    vi.stubGlobal('fetch', fetchMock);
    // Call the health wrapper and await its result union.
    const result = await getHealth();
    // Expect the wrapper to wrap the payload in an ok result.
    expect(result).toEqual({ ok: true, data: health });
    // Expect the browser to call the Vite proxy path, never the API directly.
    expect(fetchMock).toHaveBeenCalledWith('/api/health', expect.objectContaining({ signal: expect.any(AbortSignal) }));
  });

  // Verify a POST score call sends JSON and returns the score response.
  it('posts score requests and returns parsed data', async () => {
    // Create the exact /score response shape including Model A fields only.
    const score = {
      // Return the model probability.
      score: 0.91,
      // Return the frozen decision threshold.
      threshold: 0.5,
      // Return whether the score cleared the threshold.
      flagged: true,
      // Return the fixed-cut tier label.
      tier: 'HOLD',
      // Return descriptive SHAP reasons with the documented keys.
      top3_reasons: [{ feature: 'amount', shap_value: 0.2, reason: 'Amount is elevated' }],
    };
    // Stub fetch to capture the POST request and return the score body.
    const fetchMock = vi.fn(async () => mockResponse(score));
    // Install the fetch stub for this test.
    vi.stubGlobal('fetch', fetchMock);
    // Build a valid six-field event plus model selector.
    const payload = {
      // Select Model A.
      model: 'a' as const,
      // Supply a non-negative step.
      step: 1,
      // Supply a non-negative sequence.
      event_sequence: 1,
      // Supply a non-empty sender id.
      nameOrig: 'C100001',
      // Supply a non-empty recipient id.
      nameDest: 'C200001',
      // Supply a supported event type.
      type: 'TRANSFER',
      // Supply a non-negative amount.
      amount: 100,
    };
    // Call the score wrapper with the demo event.
    const result = await scoreEvent(payload);
    // Expect the parsed score payload to be returned as an ok value.
    expect(result).toEqual({ ok: true, data: score });
    // Expect the POST to target /api/score with JSON content and serialized body.
    expect(fetchMock).toHaveBeenCalledWith(
      // The Vite proxy path is the only URL the frontend uses.
      '/api/score',
      // Check method, content type, serialized body, and abort signal presence.
      expect.objectContaining({
        // Score uses POST.
        method: 'POST',
        // The body is JSON.
        headers: { 'Content-Type': 'application/json' },
        // The payload is serialized verbatim.
        body: JSON.stringify(payload),
        // The shared request timeout attaches an AbortSignal.
        signal: expect.any(AbortSignal),
      }),
    );
  });

  // Verify alerts and monitor wrappers call their documented proxy paths.
  it('builds documented paths for alerts, monitor, and ready', async () => {
    // Return empty arrays/objects shaped like the API responses.
    const fetchMock = vi.fn(async (url: string) => {
      // Serve an empty alert list for the alerts path.
      if (url.startsWith('/api/alerts')) return mockResponse([]);
      // Serve a ready payload for the readiness path.
      if (url === '/api/ready') return mockResponse({ ready: true, checks: { models: 'ok', store: 'ok', journal: 'disabled' } });
      // Serve an empty monitor mapping for the monitor path.
      return mockResponse({});
    });
    // Install the routing fetch stub.
    vi.stubGlobal('fetch', fetchMock);
    // Call each GET wrapper once.
    await getAlerts(50);
    // Call the monitor wrapper.
    await getMonitor();
    // Call the readiness wrapper.
    await getReady();
    // Expect the default alerts limit to be sent as a query parameter.
    expect(fetchMock).toHaveBeenNthCalledWith(1, '/api/alerts?limit=50', expect.anything());
    // Expect the monitor wrapper to call the proxy path.
    expect(fetchMock).toHaveBeenNthCalledWith(2, '/api/monitor', expect.anything());
    // Expect the readiness wrapper to call the proxy path.
    expect(fetchMock).toHaveBeenNthCalledWith(3, '/api/ready', expect.anything());
  });

  // Verify a 401 response becomes an unauthorized error value instead of a throw.
  it('returns an unauthorized error value for 401', async () => {
    // Stub fetch with a 401 response and a generic detail body.
    vi.stubGlobal('fetch', vi.fn(async () => mockResponse({ detail: 'Unauthorized' }, { ok: false, status: 401 })));
    // Call the wrapper and await without a try/catch to prove no throw occurs.
    const result = await getMonitor();
    // Expect the result to be an error value with the unauthorized kind and status.
    expect(result).toEqual({
      // Signal failure through the discriminated result union.
      ok: false,
      // Carry the structured error details for the UI.
      error: expect.objectContaining({ kind: 'unauthorized', status: 401 }),
    });
  });

  // Verify the 5-second timeout aborts a hanging request and returns a timeout value.
  it('returns a timeout error after 5 seconds', async () => {
    // Enable fake timers so the timeout can be advanced without waiting real time.
    vi.useFakeTimers();
    // Stub fetch with a promise that rejects only when its AbortSignal fires.
    vi.stubGlobal(
      // Install the fetch stub globally.
      'fetch',
      // Implement a hanging fetch that listens for abort.
      vi.fn((_url: string, init?: RequestInit) => new Promise<Response>((_resolve, reject) => {
        // Reject with the browser-style AbortError when the wrapper aborts.
        init?.signal?.addEventListener('abort', () => reject(new DOMException('Aborted', 'AbortError')));
      })),
    );
    // Start the health request and keep the pending promise.
    const pending = getHealth();
    // Advance fake time by exactly the 5000 ms timeout.
    await vi.advanceTimersByTimeAsync(5000);
    // Await the resolved result union.
    const result = await pending;
    // Expect a structured timeout error from the wrapper.
    expect(result).toEqual({
      // Signal failure through the result union.
      ok: false,
      // Identify the timeout kind and include a static message.
      error: expect.objectContaining({ kind: 'timeout' }),
    });
  });

  // Verify invalid JSON becomes a bad-json error value.
  it('returns a bad-json error when response JSON parsing fails', async () => {
    // Stub fetch with a 200 response whose json() rejects like malformed JSON.
    vi.stubGlobal('fetch', vi.fn(async () => ({
      // Report HTTP success so parsing is attempted.
      ok: true,
      // Use the success status code.
      status: 200,
      // Simulate malformed JSON body parsing failure.
      json: async () => {
        // Throw the same error type JSON.parse raises for invalid text.
        throw new SyntaxError('Unexpected token');
      },
    }) as unknown as Response));
    // Call the wrapper and capture the result value.
    const result = await getHealth();
    // Expect the wrapper to classify the parse failure as bad-json.
    expect(result).toEqual({
      // Signal failure through the result union.
      ok: false,
      // Identify the bad-json error kind.
      error: expect.objectContaining({ kind: 'bad-json' }),
    });
  });

  // Verify non-401 HTTP failures and network failures are also returned as values.
  it('returns http and network error values', async () => {
    // Stub fetch with a 500 response first.
    vi.stubGlobal('fetch', vi.fn(async () => mockResponse({ detail: 'boom' }, { ok: false, status: 500 })));
    // Capture the generic HTTP failure value.
    const httpResult = await getHealth();
    // Expect a structured http error carrying the status code.
    expect(httpResult).toEqual({ ok: false, error: expect.objectContaining({ kind: 'http', status: 500 }) });
    // Replace fetch with a rejected network call.
    vi.stubGlobal('fetch', vi.fn(async () => {
      // Simulate a fetch rejection such as refused connection.
      throw new TypeError('Failed to fetch');
    }));
    // Capture the network failure value.
    const networkResult = await getHealth();
    // Expect a structured network error instead of an exception.
    expect(networkResult).toEqual({ ok: false, error: expect.objectContaining({ kind: 'network' }) });
  });
});
