// Purpose: Mount the React dashboard into the index.html root element and load global monochrome styles.
// Inputs: The #root element from index.html, App component, and src/styles.css.
// Outputs: Client-side rendered dashboard in the browser.
// How to run: Loaded by index.html as a module when running `npm run dev` or the built bundle.
// Used by: index.html entry script and the Vite build pipeline.
// Import the React 19 client root factory for mounting the app.
import { createRoot } from 'react-dom/client';
// Import the dashboard shell component.
import App from './App';
// Import global black-and-white styles once for the whole app.
import './styles.css';

// Find the root mount element declared in index.html.
const rootElement = document.getElementById('root');
// Fail clearly if index.html is missing the expected root element.
if (!rootElement) {
  // Throw a plain error so Vite surfaces the configuration problem immediately.
  throw new Error('Root element #root was not found in index.html');
}
// Create the React root on the #root element.
createRoot(rootElement).render(<App />);
