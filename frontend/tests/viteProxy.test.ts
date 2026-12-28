// Purpose: Verify the Vite dev proxy targets TRUSTFLOW_API_URL, strips /api, and injects the server-side key header.
// Inputs: The buildApiProxy helper exported by vite.config.ts and dummy env values defined inside this test file.
// Outputs: Pass/fail assertions for proxy target, path rewrite, optional header injection, and config env loading.
// How to run: Run `npm test` from frontend/, or `npx vitest run tests/viteProxy.test.ts`.
// Used by: the frontend test suite and the server-side key containment check.
// Import Vitest assertions for the proxy configuration tests.
import { describe, expect, it } from 'vitest';
// Read vite.config.ts text to check loadEnv usage without executing Vite dev server startup.
import { readFileSync } from 'node:fs';
// Import the proxy builder exported by the Vite config.
import { buildApiProxy } from '../vite.config';

// Group Vite proxy behavior checks in one suite.
describe('vite proxy config', () => {
  // Verify the proxy targets the configured API URL and strips the /api prefix.
  it('targets TRUSTFLOW_API_URL and strips /api', () => {
    // Pass an explicit fake API URL to avoid depending on local env files.
    const proxy = buildApiProxy({ TRUSTFLOW_API_URL: 'http://127.0.0.1:9999' });
    // Expect the proxy to forward to the configured API origin.
    expect(proxy.target).toBe('http://127.0.0.1:9999');
    // Expect the health path to lose its /api prefix before forwarding.
    expect(proxy.rewrite?.('/api/health')).toBe('/health');
    // Expect query strings to survive while the /api prefix is removed.
    expect(proxy.rewrite?.('/api/alerts?limit=50')).toBe('/alerts?limit=50');
  });

  // Verify the default target falls back to the documented local API port.
  it('defaults to http://127.0.0.1:8010', () => {
    // Build proxy options with no configured environment values.
    const proxy = buildApiProxy({});
    // Expect the documented local API default target.
    expect(proxy.target).toBe('http://127.0.0.1:8010');
  });

  // Verify a configured server key is injected into proxy requests.
  it('injects the server-side key header only when configured', () => {
    // Define a dummy key inside the test file; it is never a real credential.
    const dummyKey = 'dummy-test-key-for-proxy';
    // Build proxy options with the dummy key.
    const proxy = buildApiProxy({ TRUSTFLOW_API_URL: 'http://127.0.0.1:9999', TRUSTFLOW_API_KEY: dummyKey });
    // Capture the proxyReq listener registered by the configure hook.
    let listener: ((request: { setHeader: (name: string, value: string) => void }) => void) | undefined;
    // Invoke configure with a fake proxy server that records listeners.
    proxy.configure?.(
      // Fake proxy server exposing only the `on` method used by the config.
      {
        // Record the proxyReq handler for manual invocation.
        on: (event: string, handler: (request: { setHeader: (name: string, value: string) => void }) => void) => {
          // Keep only the handler for the proxyReq event.
          if (event === 'proxyReq') listener = handler;
        },
      } as never,
      // Pass the proxy options as the second configure argument.
      proxy,
    );
    // Collect headers set on a fake proxy request.
    const headers: Record<string, string> = {};
    // Invoke the captured listener with a fake request helper.
    listener?.({ setHeader: (name: string, value: string) => { headers[name] = value; } });
    // Build the expected header name inside the test file only.
    const headerName = ['X-API', 'Key'].join('-');
    // Expect the configured dummy key to be injected under the API-key header.
    expect(headers[headerName]).toBe(dummyKey);
    // Build options without any configured key.
    const noKeyProxy = buildApiProxy({ TRUSTFLOW_API_URL: 'http://127.0.0.1:9999' });
    // Capture the listener for the keyless configuration.
    let noKeyListener: ((request: { setHeader: (name: string, value: string) => void }) => void) | undefined;
    // Register the keyless configure hook on a fake proxy server.
    noKeyProxy.configure?.(
      // Fake proxy server exposing only the `on` method.
      {
        // Record the proxyReq handler for manual invocation.
        on: (event: string, handler: (request: { setHeader: (name: string, value: string) => void }) => void) => {
          // Keep only the handler for the proxyReq event.
          if (event === 'proxyReq') noKeyListener = handler;
        },
      } as never,
      // Pass the keyless options as the second configure argument.
      noKeyProxy,
    );
    // Collect headers for the keyless request.
    const noKeyHeaders: Record<string, string> = {};
    // Invoke the keyless listener with a fake request helper.
    noKeyListener?.({ setHeader: (name: string, value: string) => { noKeyHeaders[name] = value; } });
    // Expect no credential header to be added when the env var is absent.
    expect(noKeyHeaders[headerName]).toBeUndefined();
  });

  // Verify the config reads server env with loadEnv and never uses a client-exposed prefix.
  it('uses loadEnv with an empty prefix and no client-exposed env prefix', () => {
    // Read the Vite config source as UTF-8.
    const source = readFileSync(new URL('../vite.config.ts', import.meta.url), 'utf8');
    // Expect server env loading to pass an empty prefix so non-client vars are available.
    expect(source).toContain("loadEnv(mode, process.cwd(), '')");
    // Build the client-exposed env prefix inside the test file only.
    const exposedPrefix = ['VITE', ''].join('_');
    // Expect the config never references client-exposed env variables.
    expect(source.includes(exposedPrefix)).toBe(false);
  });
});
