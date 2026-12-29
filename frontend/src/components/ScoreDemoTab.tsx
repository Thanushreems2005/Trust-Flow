// Purpose: Render the Score demo tab with one-event form, model selector, POST /score call, and score/tier result.
// Inputs: Controlled demo fields, EVENT_TYPES supported by the API, and the scoreEvent API wrapper.
// Outputs: Monochrome form labeled "demo input, not real bank data" with loading, empty, error, and result states.
// How to run: Rendered by App.tsx when the Score demo tab is selected; POST goes through the Vite /api proxy.
// Used by: App.tsx and the local dashboard UI.
// Import local state and the typed form event for the controlled demo form.
import { useState, type FormEvent } from 'react';
// Import the scoring wrapper and its request/response types.
import { scoreEvent, type ScoreRequest, type ScoreResponse } from '../api';
// Import the shared score formatter for monospace numeric results.
import { formatScore } from '../format';
// Import shared loading, empty, and error state views.
import { EmptyState, ErrorState, LoadingState } from './StateViews';
// Import the monochrome tier badge for the result display.
import { TierBadge } from './TierBadge';

// List the transaction types accepted by the streaming contract and form select.
const EVENT_TYPES = ['CASH_IN', 'CASH_OUT', 'DEBIT', 'PAYMENT', 'TRANSFER'] as const;

// Render the Score demo tab with a controlled demo event form and result panel.
export function ScoreDemoTab() {
  // Track the selected model key for POST /score.
  const [model, setModel] = useState<'a' | 'b'>('a');
  // Track the step field as text so invalid input can be validated before sending.
  const [step, setStep] = useState('1');
  // Track the event_sequence field as text for the same validation reason.
  const [eventSequence, setEventSequence] = useState('1');
  // Track the sender account id field.
  const [nameOrig, setNameOrig] = useState('C100001');
  // Track the recipient account id field.
  const [nameDest, setNameDest] = useState('C200001');
  // Track the selected transaction type from the supported vocabulary.
  const [type, setType] = useState<string>('TRANSFER');
  // Track the amount field as text so invalid input can be validated before sending.
  const [amount, setAmount] = useState('100.0');
  // Track whether the POST request is currently loading.
  const [loading, setLoading] = useState(false);
  // Track the last successful score response for display.
  const [result, setResult] = useState<ScoreResponse | null>(null);
  // Track validation or API errors as display text.
  const [error, setError] = useState<string | null>(null);

  // Validate fields, post one event, and map the result value into UI state.
  function handleSubmit(event: FormEvent<HTMLFormElement>) {
    // Prevent the browser from navigating on form submission.
    event.preventDefault();
    // Parse the numeric fields once for validation and submission.
    const stepNumber = Number(step);
    // Parse the event sequence for integer validation.
    const sequenceNumber = Number(eventSequence);
    // Parse the amount for finite non-negative validation.
    const amountNumber = Number(amount);
    // Reject an empty or non-integer step before calling the API.
    if (step.trim() === '' || !Number.isInteger(stepNumber) || stepNumber < 0) {
      // Clear any stale result and show a specific validation error.
      setResult(null);
      // Explain the accepted step format.
      setError('Step must be a non-negative integer.');
      // Stop before sending an invalid request.
      return;
    }
    // Reject an empty or non-integer event sequence before calling the API.
    if (eventSequence.trim() === '' || !Number.isInteger(sequenceNumber) || sequenceNumber < 0) {
      // Clear any stale result and show a specific validation error.
      setResult(null);
      // Explain the accepted sequence format.
      setError('Event sequence must be a non-negative integer.');
      // Stop before sending an invalid request.
      return;
    }
    // Reject empty account ids before calling the API.
    if (nameOrig.trim() === '' || nameDest.trim() === '') {
      // Clear any stale result and show a specific validation error.
      setResult(null);
      // Explain that both account ids are required.
      setError('Both sender and recipient account ids are required.');
      // Stop before sending an invalid request.
      return;
    }
    // Reject an empty, non-finite, or negative amount before calling the API.
    if (amount.trim() === '' || !Number.isFinite(amountNumber) || amountNumber < 0) {
      // Clear any stale result and show a specific validation error.
      setResult(null);
      // Explain the accepted amount format.
      setError('Amount must be a finite non-negative number.');
      // Stop before sending an invalid request.
      return;
    }
    // Build the strict model-plus-six-field payload for POST /score.
    const payload: ScoreRequest = {
      // Send the selected model key.
      model,
      // Send the validated integer step.
      step: stepNumber,
      // Send the validated integer event sequence.
      event_sequence: sequenceNumber,
      // Send the trimmed sender account id.
      nameOrig: nameOrig.trim(),
      // Send the trimmed recipient account id.
      nameDest: nameDest.trim(),
      // Send the selected transaction type.
      type,
      // Send the validated numeric amount.
      amount: amountNumber,
    };
    // Show loading and clear previous result/error before the request starts.
    setLoading(true);
    // Clear any stale error while the new request runs.
    setError(null);
    // Clear any stale result while the new request runs.
    setResult(null);
    // Call the wrapper and handle its returned result value without throwing.
    void scoreEvent(payload).then((outcome) => {
      // Map a successful response into the result state.
      if (outcome.ok) {
        // Store the parsed score response for rendering.
        setResult(outcome.data);
      } else {
        // Store the mapped API error message for the error state.
        setError(`Score failed: ${outcome.error.message}`);
      }
      // End loading regardless of success or failure.
      setLoading(false);
    });
  }

  // Render the form and result panels.
  return (
    // Section wrapper for tab spacing and semantics.
    <section className="tab-panel" aria-label="Score demo">
      {/* Header row naming the tab. */}
      <div className="panel-header">
        {/* Name the tab section. */}
        <h2>Score demo</h2>
      </div>
      {/* Two-column layout holds the form and result panel side by side. */}
      <div className="grid-two">
        {/* Form panel collects one demo event. */}
        <form className="panel" onSubmit={handleSubmit}>
          {/* Visible warning that demo fields are synthetic, not real bank data. */}
          <p className="notice">demo input, not real bank data</p>
          {/* Grid of labeled controlled inputs. */}
          <div className="form-grid">
            {/* Model selector chooses Model A or Model B. */}
            <label className="field">
              {/* Field label text. */}
              Model
              {/* Controlled select bound to the model state. */}
              <select value={model} onChange={(event) => setModel(event.target.value as 'a' | 'b')}>
                {/* Model A option. */}
                <option value="a">Model A (XGBoost)</option>
                {/* Model B option. */}
                <option value="b">Model B (logistic)</option>
              </select>
            </label>
            {/* Step input for the non-negative integer step. */}
            <label className="field">
              {/* Field label text. */}
              Step
              {/* Controlled number input bound to the step state. */}
              <input type="number" min="0" step="1" value={step} onChange={(event) => setStep(event.target.value)} />
            </label>
            {/* Event sequence input for the monotonic per-model sequence. */}
            <label className="field">
              {/* Field label text. */}
              Event sequence
              {/* Controlled number input bound to the event sequence state. */}
              <input type="number" min="0" step="1" value={eventSequence} onChange={(event) => setEventSequence(event.target.value)} />
            </label>
            {/* Sender account id input. */}
            <label className="field">
              {/* Field label text. */}
              Sender (nameOrig)
              {/* Controlled text input bound to the sender state. */}
              <input type="text" value={nameOrig} onChange={(event) => setNameOrig(event.target.value)} />
            </label>
            {/* Recipient account id input. */}
            <label className="field">
              {/* Field label text. */}
              Recipient (nameDest)
              {/* Controlled text input bound to the recipient state. */}
              <input type="text" value={nameDest} onChange={(event) => setNameDest(event.target.value)} />
            </label>
            {/* Transaction type select limited to the five API-supported types. */}
            <label className="field">
              {/* Field label text. */}
              Type
              {/* Controlled select bound to the type state. */}
              <select value={type} onChange={(event) => setType(event.target.value)}>
                {/* Map each supported transaction type to an option. */}
                {EVENT_TYPES.map((option) => (
                  // Use the type text as both value and key.
                  <option key={option} value={option}>{option}</option>
                ))}
              </select>
            </label>
            {/* Amount input for a finite non-negative amount. */}
            <label className="field">
              {/* Field label text. */}
              Amount
              {/* Controlled number input bound to the amount state. */}
              <input type="number" min="0" step="any" value={amount} onChange={(event) => setAmount(event.target.value)} />
            </label>
          </div>
          {/* Hint that the API rejects duplicate or backward sequences per model. */}
          <p className="muted note">event_sequence must increase for each request to the same model.</p>
          {/* Submit action row disables the button while loading. */}
          <div className="form-actions">
            {/* Submit sends the demo event to POST /score through the proxy. */}
            <button type="submit" className="button button-primary" disabled={loading}>{loading ? 'Scoring...' : 'Score event'}</button>
          </div>
        </form>
        {/* Result panel shows loading, error, empty, or score/tier result. */}
        <section className="panel" aria-live="polite">
          {/* Label the result panel. */}
          <h3>Result</h3>
          {/* Show loading while the score request is in flight. */}
          {loading ? <LoadingState label="Scoring event..." /> : null}
          {/* Show mapped validation or API error after a failed call. */}
          {!loading && error ? <ErrorState message={error} /> : null}
          {/* Show score and tier after a successful score response. */}
          {/* Result grid displays score, tier, flagged, and threshold. */}
          {!loading && !error && result ? (
            <div className="score-result">
              {/* Score value in large monospace type. */}
              <div><p className="meta-label">Score</p><p className="score-value mono">{formatScore(result.score)}</p></div>
              {/* Tier rendered with its monochrome badge style. */}
              <div><p className="meta-label">Tier</p><TierBadge tier={result.tier} /></div>
              {/* Flagged boolean as yes or no. */}
              <div><p className="meta-label">Flagged</p><p>{result.flagged ? 'yes' : 'no'}</p></div>
              {/* Threshold value in monospace. */}
              <div><p className="meta-label">Threshold</p><p className="mono">{formatScore(result.threshold)}</p></div>
            </div>
          ) : null}
          {/* Show an empty state before the first submission. */}
          {!loading && !error && !result ? <EmptyState label="No score yet. Submit one demo event to see score and tier." /> : null}
        </section>
      </div>
    </section>
  );
}
