// Purpose: Configure the Vite/React build, Vitest, and the local /api dev proxy that injects the server-side credential.
// Inputs: Server environment variables TRUSTFLOW_API_URL and TRUSTFLOW_API_KEY loaded through loadEnv with an empty prefix.
// Outputs: Vite config with proxy rewrite and header injection, React plugin, and Vitest settings; also exports buildApiProxy for tests.
// How to run: Consumed by `npm run dev`, `npm run build`, and `npm test` from frontend/.
// Used by: the frontend dev server, build pipeline, Vitest, and tests/viteProxy.test.ts.

// Import Vite helpers for env loading and proxy option typing.
import { loadEnv, type ProxyOptions } from 'vite';
// Import the Vitest-aware defineConfig so the test block is typed alongside server config.
import { defineConfig } from 'vitest/config';
// Import the React plugin so TSX files use the automatic JSX runtime during dev/build/test.
import react from '@vitejs/plugin-react';

// Build the /api proxy options from server-side env values so tests can verify them directly.
export function buildApiProxy(env: Record<string, string | undefined>): ProxyOptions {
  // Fall back to the documented local FastAPI port when no API URL is configured.
  const target = env.TRUSTFLOW_API_URL || 'http://127.0.0.1:8010';
  // Read the optional shared credential only in Node-side config code, never in browser bundles.
  const serverCredential = env.TRUSTFLOW_API_KEY || '';
  // Return Vite proxy options that forward /api requests to the FastAPI service.
  return {
    // Send proxied requests to the configured FastAPI origin.
    target,
    // Rewrite the Host header to match the API target for local uvicorn.
    changeOrigin: true,
    // Strip the /api prefix so /api/health becomes /health on the FastAPI service.
    rewrite: (path) => path.replace(/^\/api/, ''),
    // Attach a proxyReq listener to add the server-side credential header per request.
    configure: (proxy) => {
      // Listen on Vite's outbound proxyReq event before the request leaves the dev server.
      proxy.on('proxyReq', (proxyReq) => {
        // Add the header only when a non-empty credential is configured.
        if (serverCredential) {
          // Inject the shared credential from the gitignored server env into the proxied request.
          proxyReq.setHeader('X-API-Key', serverCredential);
        }
      });
    },
  };
}

// Export the Vite config function so dev, build, and test share one config.
export default defineConfig(({ mode }) => {
  // Load all env keys server-side with an empty prefix so non-client variables are available to this config only.
  const env = loadEnv(mode, process.cwd(), '');
  // Return the complete Vite and Vitest configuration.
  return {
    // Enable React TSX transformation with the automatic runtime.
    plugins: [react()],
    // Configure the local development server.
    server: {
      // Proxy only the /api prefix to the FastAPI service.
      proxy: {
        // Route every /api request through the server-side proxy helper.
        '/api': buildApiProxy(env),
      },
    },
    // Configure Vitest to run the dashboard tests under tests/.
    test: {
      // Include only TypeScript and TSX test files in the dedicated tests directory.
      include: ['tests/**/*.test.{ts,tsx}'],
    },
  };
});
