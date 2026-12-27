# Purpose: Run the A26 synthetic two-model HTTP load test and compute aggregate latency and throughput statistics.
# Inputs: Base URL argument, test-only TRUSTFLOW_API_KEY environment value, synthetic event stream generated with random seed 7, 20 warm-up events per model, and 500 measured events per model.
# Outputs: Console-only aggregate rows per model with p50, p95, p99, max, mean, throughput, measured non-200 count, and warm-up non-200 count; no raw event lists are printed.
# How to run: $env:TRUSTFLOW_API_KEY="<dummy-key>"; .venv\Scripts\python.exe scripts\load_test.py --url http://127.0.0.1:8010
# Used by: docs/load-test.md and tests/test_load_test_stats.py.

# Use argparse for explicit base URL and request timeout options.
import argparse

# Use http.client so the load generator stays stdlib-only and reuses one ordered connection per model.
import http.client

# Use json to serialize each six-field synthetic event request body.
import json

# Use math for nearest-rank percentile index calculation.
import math

# Use os to read the test-only API key from the environment without hardcoding it.
import os

# Use random with seed 7 to build deterministic synthetic events.
import random

# Use sys to return a non-zero process code when requests fail.
import sys

# Use threading so model a and model b streams run in parallel with one ordered thread per model.
import threading

# Use time.perf_counter for monotonic per-request and measured-phase wall timings.
import time

# Use urlparse to split the base URL into host, port, and path.
from urllib.parse import urlparse

# Fix the random seed required by A26 for reproducible synthetic event generation.
RANDOM_SEED = 7

# Define twelve made-up sender IDs for the synthetic event stream.
SENDERS = tuple(f"LOAD_S_{index:02d}" for index in range(1, 13))

# Define twelve made-up recipient IDs for the synthetic event stream.
RECIPIENTS = tuple(f"LOAD_R_{index:02d}" for index in range(1, 13))

# Limit synthetic transaction types to valid six-field contract values.
EVENT_TYPES = ("TRANSFER", "CASH_OUT")

# Discard twenty warm-up events per model before measurement.
WARMUP_EVENTS = 20

# Measure five hundred events per model after warm-up.
MEASURED_EVENTS = 500

# Exercise both supported model streams in parallel.
MODELS = ("a", "b")


# Turn latency samples in milliseconds into nearest-rank percentile, max, mean, and throughput aggregates.
def summarize_latencies(latencies_ms, elapsed_seconds):
    # Reject an empty sample list because percentiles and throughput are undefined.
    if not latencies_ms:
        # Raise a clear validation error instead of returning misleading zeros.
        raise ValueError("latencies_ms must not be empty")

    # Reject non-positive elapsed time because throughput would be invalid.
    if elapsed_seconds <= 0:
        # Raise a clear validation error for invalid timing input.
        raise ValueError("elapsed_seconds must be positive")

    # Sort a float copy so the caller list is not mutated and percentiles are order-independent.
    ordered = sorted(float(value) for value in latencies_ms)

    # Compute a nearest-rank percentile using ceil(p * n) with a one-based rank.
    def percentile(fraction):
        # Convert the nearest one-based rank into a zero-based sorted-list index.
        index = math.ceil(fraction * len(ordered)) - 1
        # Clamp the index to the valid sorted-list range.
        return ordered[max(0, min(index, len(ordered) - 1))]

    # Return only the six required aggregate fields keyed with explicit units.
    return {
        # p50 is the median nearest-rank latency in milliseconds.
        "p50_ms": percentile(0.50),
        # p95 is the 95th nearest-rank latency in milliseconds.
        "p95_ms": percentile(0.95),
        # p99 is the 99th nearest-rank latency in milliseconds.
        "p99_ms": percentile(0.99),
        # max is the largest observed latency in milliseconds.
        "max_ms": ordered[-1],
        # mean is the arithmetic mean latency in milliseconds.
        "mean_ms": sum(ordered) / len(ordered),
        # throughput is completed requests divided by measured wall seconds.
        "throughput_rps": len(ordered) / elapsed_seconds,
    }


# Build the deterministic warm-up plus measured synthetic event stream.
def build_events(total_events):
    # Reset the global random generator with the required seed 7.
    random.seed(RANDOM_SEED)

    # Collect event dictionaries in strictly increasing sequence and step order.
    events = []

    # Create one event for each sequence number starting at one.
    for sequence in range(1, total_events + 1):
        # Append one valid six-field event with made-up accounts and deterministic random values.
        events.append(
            {
                # Increase step monotonically with each event.
                "step": sequence,
                # Increase event_sequence strictly monotonically per model.
                "event_sequence": sequence,
                # Choose one of twelve made-up senders.
                "nameOrig": random.choice(SENDERS),
                # Choose one of twelve made-up recipients.
                "nameDest": random.choice(RECIPIENTS),
                # Choose a valid transaction type.
                "type": random.choice(EVENT_TYPES),
                # Choose a finite positive amount rounded to cents.
                "amount": round(random.uniform(10.0, 2500.0), 2),
            }
        )

    # Return the full ordered synthetic stream.
    return events


# Parse the base URL into an HTTP host, port, and /score endpoint path.
def parse_base_url(base_url):
    # Split the supplied URL into standard components.
    parsed = urlparse(base_url)

    # Require plain HTTP because the load script uses http.client.HTTPConnection.
    if parsed.scheme != "http" or not parsed.hostname:
        # Raise a clear error for unsupported or malformed URLs.
        raise ValueError("url must be an http://host:port base URL")

    # Use the explicit port or the default HTTP port.
    port = parsed.port or 80

    # Preserve any base path prefix and append the scoring route.
    endpoint_path = parsed.path.rstrip("/") + "/score"

    # Return host, port, and score path for connection setup and requests.
    return parsed.hostname, port, endpoint_path


# Send one JSON scoring request and return the HTTP status plus elapsed milliseconds.
def post_event(connection, endpoint_path, model, event, api_key, timeout):
    # Copy the six-field event into a request payload with the model selector.
    payload = dict(event)

    # Add the target model without mutating the shared event dictionary.
    payload["model"] = model

    # Encode the payload as compact UTF-8 JSON bytes.
    body = json.dumps(payload, separators=(",", ":")).encode("utf-8")

    # Build required JSON and length headers.
    headers = {
        # Declare the request body as JSON.
        "Content-Type": "application/json",
        # Send the exact body byte length.
        "Content-Length": str(len(body)),
    }

    # Attach the shell-supplied test API key header without logging its value.
    headers["X-API-Key"] = api_key

    # Start a monotonic timer before sending the request.
    started = time.perf_counter()

    # Attempt the request and read the full response so the connection can be reused.
    try:
        # Send the POST request to the scoring endpoint.
        connection.request("POST", endpoint_path, body=body, headers=headers)
        # Read the response status and body from the server.
        response = connection.getresponse()
        # Drain the response body to keep the persistent connection reusable.
        response.read()
        # Record the numeric HTTP status code.
        status = response.status
    # Treat connection or protocol errors as a failed non-200 response.
    except (OSError, http.client.HTTPException):
        # Use zero to mark transport failures separately from HTTP status codes.
        status = 0

    # Compute elapsed milliseconds from the monotonic start time.
    latency_ms = (time.perf_counter() - started) * 1000.0

    # Return the observed status and latency sample.
    return status, latency_ms


# Run one ordered model stream with warm-up discarded and measured samples aggregated.
def run_model_stream(
    host,
    port,
    endpoint_path,
    api_key,
    model,
    events,
    timeout,
    start_barrier,
    results,
    errors,
    results_lock,
):
    # Open one persistent HTTP connection for this model's ordered stream.
    connection = http.client.HTTPConnection(host, port, timeout=timeout)

    # Count non-200 responses during discarded warm-up requests.
    warmup_non_200 = 0

    # Send the warm-up prefix and discard its latency samples.
    for event in events[:WARMUP_EVENTS]:
        # Issue one ordered warm-up scoring request.
        status, _ = post_event(connection, endpoint_path, model, event, api_key, timeout)
        # Count any warm-up response that is not HTTP 200.
        if status != 200:
            # Increment the discarded warm-up failure counter.
            warmup_non_200 += 1

    # Align both model threads before starting measured timings together.
    start_barrier.wait()

    # Collect latency samples only for measured requests.
    latencies = []

    # Count non-200 responses during measured requests.
    measured_non_200 = 0

    # Start the measured-phase timer immediately before the first measured request.
    measured_started = time.perf_counter()

    # Send each measured event in strict sequence order on this model's connection.
    for event in events[WARMUP_EVENTS:]:
        # Issue one measured scoring request and measure its latency.
        status, latency_ms = post_event(
            connection,
            endpoint_path,
            model,
            event,
            api_key,
            timeout,
        )
        # Keep the measured latency sample even for failed responses.
        latencies.append(latency_ms)
        # Count any measured response that is not HTTP 200.
        if status != 200:
            # Increment the measured failure counter.
            measured_non_200 += 1

    # Stop the measured-phase timer after the final measured response.
    elapsed_seconds = time.perf_counter() - measured_started

    # Close the per-model HTTP connection after all measured requests complete.
    connection.close()

    # Compute p50, p95, p99, max, mean, and throughput aggregates from measured samples.
    summary = summarize_latencies(latencies, elapsed_seconds)

    # Record how many measured responses were not HTTP 200.
    summary["non_200_responses"] = measured_non_200

    # Record how many discarded warm-up responses were not HTTP 200.
    summary["warmup_non_200_responses"] = warmup_non_200

    # Record elapsed measured-phase seconds for transparent reporting.
    summary["elapsed_seconds"] = elapsed_seconds

    # Store this model's aggregate summary safely for the main thread.
    with results_lock:
        # Save the aggregate summary under the model key.
        results[model] = summary


# Run both model threads and return aggregate summaries or an error exit code.
def run_load_test(base_url, api_key, timeout):
    # Split the base URL into connection details and endpoint path.
    host, port, endpoint_path = parse_base_url(base_url)

    # Build the deterministic warm-up plus measured event stream once.
    events = build_events(WARMUP_EVENTS + MEASURED_EVENTS)

    # Share aggregate results between threads under a lock.
    results = {}

    # Collect only exception class names if a worker thread fails unexpectedly.
    errors = []

    # Protect shared result and error containers across worker threads.
    results_lock = threading.Lock()

    # Make both model threads wait for each other before measured timing begins.
    start_barrier = threading.Barrier(len(MODELS))

    # Keep thread handles for a clean join after both streams finish.
    threads = []

    # Define a worker wrapper that records only safe exception class names.
    def worker(model):
        # Attempt the model stream and translate unexpected failures into an error marker.
        try:
            # Run the ordered stream for this model.
            run_model_stream(
                host,
                port,
                endpoint_path,
                api_key,
                model,
                events,
                timeout,
                start_barrier,
                results,
                errors,
                results_lock,
            )
        # Catch unexpected worker failures without printing raw event data or secrets.
        except Exception as error:
            # Record only the model key and exception class name.
            with results_lock:
                # Append one safe failure marker.
                errors.append(f"{model}:{type(error).__name__}")

    # Create one thread per model so both ordered streams run in parallel.
    for model in MODELS:
        # Build a thread targeting this model's worker wrapper.
        thread = threading.Thread(target=worker, args=(model,), name=f"load-model-{model}")

        # Start the model worker immediately so streams run concurrently.
        thread.start()

        # Retain the thread handle for joining.
        threads.append(thread)

    # Wait for both model streams to finish before computing the exit code.
    for thread in threads:
        # Join each model worker.
        thread.join()

    # Return failure markers and collected aggregates to the CLI layer.
    return results, errors


# Print aggregate-only markdown rows for each model and return a failure-aware exit code.
def main(argv=None):
    # Build the CLI parser with only URL and timeout options.
    parser = argparse.ArgumentParser(
        description="Run the A26 synthetic two-model load test against the TrustFlow API."
    )

    # Require an explicit base URL so the target port is never hidden in code.
    parser.add_argument("--url", required=True, help="Base URL such as http://127.0.0.1:8010")

    # Allow a bounded per-request timeout in seconds.
    parser.add_argument("--timeout", type=float, default=30.0, help="Per-request timeout seconds")

    # Parse command-line arguments.
    args = parser.parse_args(argv)

    # Read the test-only API key from the shell environment.
    api_key = os.environ.get("TRUSTFLOW_API_KEY", "")

    # Fail clearly when the shell has not supplied the required API key.
    if not api_key:
        # Print a key-free usage error and return a non-zero code.
        print("TRUSTFLOW_API_KEY must be set in the environment", file=sys.stderr)
        # Return a CLI usage failure code.
        return 2

    # Execute both model streams and collect aggregate summaries plus safe errors.
    results, errors = run_load_test(args.url, api_key, args.timeout)

    # Print an aggregate header only, never raw event payloads or IDs.
    print(
        "model|warmup_discarded|measured|p50_ms|p95_ms|p99_ms|max_ms|mean_ms|throughput_rps|non_200|warmup_non_200"
    )

    # Print one aggregate row per model in stable model order.
    for model in MODELS:
        # Read the model summary when the worker completed successfully.
        summary = results.get(model)

        # Print an explicit missing-result marker if the worker failed.
        if summary is None:
            # Report only that no aggregate exists for this model.
            print(f"{model}|-|-|-|-|-|-|-|-|-|-|-")

            # Continue to any remaining model row.
            continue

        # Print the aggregate-only markdown row with stable numeric formatting.
        print(
            f"{model}|{WARMUP_EVENTS}|{MEASURED_EVENTS}"
            f"|{summary['p50_ms']:.3f}|{summary['p95_ms']:.3f}"
            f"|{summary['p99_ms']:.3f}|{summary['max_ms']:.3f}"
            f"|{summary['mean_ms']:.3f}|{summary['throughput_rps']:.3f}"
            f"|{summary['non_200_responses']}|{summary['warmup_non_200_responses']}"
        )

    # Report safe worker error markers if any model thread failed unexpectedly.
    if errors:
        # Print only model keys and exception class names.
        print("worker_errors=" + ",".join(errors), file=sys.stderr)

    # Succeed only when both models returned summaries with zero non-200 responses and no worker errors.
    failed = bool(errors) or any(
        model not in results
        or results[model]["non_200_responses"] != 0
        or results[model]["warmup_non_200_responses"] != 0
        for model in MODELS
    )

    # Return zero on a clean load test and one when any response or worker failed.
    return 1 if failed else 0


# Run the CLI only when invoked as a script, keeping summarize_latencies importable by tests.
if __name__ == "__main__":
    # Exit with the aggregate run's success or failure code.
    raise SystemExit(main())
