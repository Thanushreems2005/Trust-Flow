// Purpose: Compose the four-tab dashboard shell, navigation, active tab content, and required prototype footer.
// Inputs: Tab components StatusTab, MonitorTab, AlertsTab, and ScoreDemoTab plus local active-tab state.
// Outputs: Monochrome black-and-white dashboard layout with four tabs and the exact prototype disclaimer footer.
// How to run: Rendered by main.tsx after `npm run dev` from frontend/.
// Used by: src/main.tsx and the local dashboard UI.
// Import local state to track the active tab selection.
import { useState } from 'react';
// Import the Status tab showing /health and /ready data.
import { StatusTab } from './components/StatusTab';
// Import the Monitor tab showing /monitor snapshots.
import { MonitorTab } from './components/MonitorTab';
// Import the Alerts tab showing /alerts rows and tier counts.
import { AlertsTab } from './components/AlertsTab';
// Import the Score demo tab showing the one-event form and result.
import { ScoreDemoTab } from './components/ScoreDemoTab';

// Define the four dashboard tabs in fixed display order.
const TABS = [
  // First tab shows service health and readiness.
  { id: 'status', label: 'Status' },
  // Second tab shows per-model alert-volume monitors.
  { id: 'monitor', label: 'Monitor' },
  // Third tab shows stored flagged alerts.
  { id: 'alerts', label: 'Alerts' },
  // Fourth tab shows the single-event scoring demo.
  { id: 'score', label: 'Score demo' },
] as const;

// Derive the union of allowed tab ids from the tab list.
type TabId = (typeof TABS)[number]['id'];

// Select the component for the currently active tab.
function ActiveTab({ tab }: { tab: TabId }) {
  // Render the Status tab when selected.
  if (tab === 'status') return <StatusTab />;
  // Render the Monitor tab when selected.
  if (tab === 'monitor') return <MonitorTab />;
  // Render the Alerts tab when selected.
  if (tab === 'alerts') return <AlertsTab />;
  // Render the Score demo tab for the remaining score value.
  return <ScoreDemoTab />;
}

// Render the dashboard shell with navigation, active tab content, and footer.
export default function App() {
  // Track the currently selected tab and default to Status.
  const [activeTab, setActiveTab] = useState<TabId>('status');
  // Render the header, tab list, active panel, and footer.
  return (
    // Root shell uses flex column layout from CSS to keep the footer at the bottom.
    <div className="app-shell">
      {/* Header names the dashboard and provides short context. */}
      <header className="app-header">
        {/* Page title uses sans-serif white text. */}
        <h1>TrustFlow Dashboard</h1>
        {/* Muted subtitle states the local API context. */}
        <p className="muted">Local scoring API console</p>
      </header>
      {/* Navigation row provides accessible tab buttons. */}
      <nav className="tabs" role="tablist" aria-label="Dashboard sections">
        {/* Render one tab button per configured tab. */}
        {TABS.map((tab) => (
          // Use the tab id as the stable React key on a single-line opening tag.
          <button key={tab.id} type="button" role="tab" aria-selected={activeTab === tab.id} className={activeTab === tab.id ? 'tab tab-active' : 'tab'} onClick={() => setActiveTab(tab.id)}>
            {/* Visible tab label. */}
            {tab.label}
          </button>
        ))}
      </nav>
      {/* Main region renders only the active tab component. */}
      <main className="app-main">
        {/* Render the component matching the active tab id. */}
        <ActiveTab tab={activeTab} />
      </main>
      {/* Footer carries the exact required prototype disclaimer text. */}
      <footer className="app-footer">Prototype. Synthetic and benchmark data. Not production.</footer>
    </div>
  );
}
