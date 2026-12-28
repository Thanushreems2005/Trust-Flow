// Purpose: Verify no frontend source file under src/ contains the API-key header name or server key environment names.
// Inputs: Recursive reads of frontend/src files using Node fs.
// Outputs: Pass/fail assertions that browser code never handles the proxy-injected credential.
// How to run: Run `npm test` from frontend/, or `npx vitest run tests/srcHygiene.test.ts`.
// Used by: the frontend test suite and the security check for key containment.
// Import Vitest assertions for the source scanning tests.
import { describe, expect, it } from 'vitest';
// Read directory entries recursively to inspect every source file.
import { readdirSync, readFileSync } from 'node:fs';
// Convert import.meta.url into a filesystem path for the src directory.
import { fileURLToPath } from 'node:url';
// Join nested paths portably on Windows and Unix.
import { join } from 'node:path';

// Collect every file path under a directory recursively for content scanning.
function listFiles(directory: string): string[] {
  // Accumulate matching file paths from each directory entry.
  const results: string[] = [];
  // Walk each entry returned by readdirSync.
  for (const entry of readdirSync(directory, { withFileTypes: true })) {
    // Build the full path for the entry.
    const fullPath = join(directory, entry.name);
    // Recurse into subdirectories so nested source files are also scanned.
    if (entry.isDirectory()) results.push(...listFiles(fullPath));
    // Otherwise record the file path for scanning.
    else results.push(fullPath);
  }
  // Return the complete list of source files.
  return results;
}

// Group source hygiene checks in one suite.
describe('frontend source hygiene', () => {
  // Locate the frontend/src directory relative to this test file.
  const srcDirectory = fileURLToPath(new URL('../src', import.meta.url));
  // Read all files under src/ once for the assertions.
  const files = listFiles(srcDirectory);

  // Ensure the scan has real files so a missing directory cannot silently pass.
  it('finds source files under src/', () => {
    // Require at least one source file in the dashboard.
    expect(files.length).toBeGreaterThan(0);
  });

  // Ensure the proxy-injected header name never appears in browser source.
  it('contains no API-key header literal under src/', () => {
    // Build the forbidden header literal inside the test file only.
    const forbiddenHeader = ['X-API', 'Key'].join('-');
    // Check every source file for the forbidden literal.
    for (const file of files) {
      // Read the file as UTF-8 text.
      const content = readFileSync(file, 'utf8');
      // Fail with the offending path if the header literal is present.
      expect(content.includes(forbiddenHeader), `forbidden header literal in ${file}`).toBe(false);
    }
  });

  // Ensure browser source never references server-only key environment names.
  it('contains no server key env name or client-exposed prefix under src/', () => {
    // Build the server key env name inside the test file only.
    const serverKeyEnv = ['TRUSTFLOW', 'API', 'KEY'].join('_');
    // Build the client-exposed env prefix inside the test file only.
    const exposedPrefix = ['VITE', ''].join('_');
    // Check every source file for either forbidden credential-related token.
    for (const file of files) {
      // Read the file as UTF-8 text.
      const content = readFileSync(file, 'utf8');
      // Fail if the server key env name appears in browser source.
      expect(content.includes(serverKeyEnv), `server key env name in ${file}`).toBe(false);
      // Fail if the client-exposed env prefix appears in browser source.
      expect(content.includes(exposedPrefix), `client-exposed env prefix in ${file}`).toBe(false);
    }
  });
});
