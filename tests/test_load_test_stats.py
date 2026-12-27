# Purpose: Define the failing-first contract for the pure latency statistics helper used by the A26 load test script.
# Inputs: Fixed synthetic latency lists and fixed elapsed durations passed directly to summarize_latencies.
# Outputs: Unittest pass/fail results for p50, p95, p99, max, mean, throughput, sorting, and empty-input validation.
# How to run: .venv\Scripts\python.exe -m unittest tests.test_load_test_stats -v
# Used by: scripts/load_test.py and the A26 load-test reporting workflow.

# Use unittest for the repository test style.
import unittest

# Import the pure latency summary function from the load test script under test.
from scripts.load_test import summarize_latencies


# Cover the deterministic aggregate calculations required by A26.
class LoadTestStatsTests(unittest.TestCase):
    # Verify nearest-rank percentiles and throughput on a fixed sorted hundred-point list.
    def test_fixed_hundred_point_list_returns_expected_aggregates(self):
        # Build the fixed latency list from one through one hundred milliseconds.
        latencies = [float(value) for value in range(1, 101)]
        # Compute aggregates using a fixed ten-second elapsed duration.
        summary = summarize_latencies(latencies, 10.0)
        # Require the exact aggregate dictionary with nearest-rank percentiles and throughput.
        self.assertEqual(
            summary,
            {
                # p50 is the 50th ranked value because ceil(0.50 * 100) is 50.
                "p50_ms": 50.0,
                # p95 is the 95th ranked value because ceil(0.95 * 100) is 95.
                "p95_ms": 95.0,
                # p99 is the 99th ranked value because ceil(0.99 * 100) is 99.
                "p99_ms": 99.0,
                # Maximum is the largest latency value.
                "max_ms": 100.0,
                # Mean is the average of one through one hundred milliseconds.
                "mean_ms": 50.5,
                # Throughput is one hundred completions divided by ten seconds.
                "throughput_rps": 10.0,
            },
        )

    # Verify the helper sorts unsorted inputs before calculating all aggregates.
    def test_unsorted_fixed_list_sorts_before_aggregates(self):
        # Supply a deliberately unsorted five-value latency list.
        latencies = [100.0, 10.0, 50.0, 20.0, 40.0]
        # Compute aggregates using a half-second elapsed duration.
        summary = summarize_latencies(latencies, 0.5)
        # Require sorted nearest-rank percentiles, mean, and throughput.
        self.assertEqual(
            summary,
            {
                # Sorted middle value for five observations is forty milliseconds.
                "p50_ms": 40.0,
                # Nearest-rank p95 selects the fifth ranked value.
                "p95_ms": 100.0,
                # Nearest-rank p99 also selects the fifth ranked value.
                "p99_ms": 100.0,
                # Maximum remains one hundred milliseconds after sorting.
                "max_ms": 100.0,
                # Mean of ten, twenty, forty, fifty, and one hundred is forty-four.
                "mean_ms": 44.0,
                # Throughput is five completions divided by half a second.
                "throughput_rps": 10.0,
            },
        )

    # Verify a single-latency list produces identical percentile, max, and mean values.
    def test_single_value_list_returns_same_value_for_all_latency_fields(self):
        # Compute aggregates for one five-millisecond request over one second.
        summary = summarize_latencies([5.0], 1.0)
        # Require every latency statistic to equal the single observation.
        self.assertEqual(
            summary,
            {
                # p50 equals the only value.
                "p50_ms": 5.0,
                # p95 equals the only value.
                "p95_ms": 5.0,
                # p99 equals the only value.
                "p99_ms": 5.0,
                # Max equals the only value.
                "max_ms": 5.0,
                # Mean equals the only value.
                "mean_ms": 5.0,
                # Throughput is one completion divided by one second.
                "throughput_rps": 1.0,
            },
        )

    # Verify an empty latency list is rejected instead of producing misleading zeros.
    def test_empty_latency_list_raises_value_error(self):
        # Require the helper to reject an empty list with a clear ValueError.
        with self.assertRaises(ValueError):
            # Passing no samples cannot produce percentiles or throughput.
            summarize_latencies([], 1.0)


# Run the statistics contract directly when invoked as a script.
if __name__ == "__main__":
    # Start unittest discovery for this module.
    unittest.main()
