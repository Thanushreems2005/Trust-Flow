# Kafka streaming demo (Round K6)

Purpose: Provide repeatable K6 run steps for the Model B streaming demo and record its explicit operating limits.
Inputs: Docker Desktop with the local single-node Kafka broker, `.venv`, `docker/create_topics.py`, frozen Model B artifacts, and the synthetic_ato raw event stream.
Outputs: Progress lines every 500 events, flagged score lines, a final summary line, and automatic deletion of unique Kafka demo topics.
How to run: Follow the commands in the Run steps section below from the repository root.
Used by: reviewers, the K6 packaging gate, and the merge-tag audit for `kafka-demo-v1`.

## 1 Run steps

1. Start the local Kafka broker from the repository root:

   ```powershell
   docker compose -f docker/docker-compose.yml up -d
   ```

2. Create and verify the four shared one-partition topics:

   ```powershell
   .\.venv\Scripts\python.exe docker\create_topics.py
   ```

3. Run the broker-free fake-broker demo:

   ```powershell
   .\.venv\Scripts\python.exe -m src.streaming.step04_demo --events 2000 --broker fake
   ```

4. Run the real-Kafka demo against the local broker:

   ```powershell
   .\.venv\Scripts\python.exe -m src.streaming.step04_demo --events 2000 --broker kafka
   ```

5. Observe the output lines:
   - `PROGRESS_JSON: {"events": 500}`, `1000`, `1500`, and `2000` show progress every 500 events.
   - `FLAGGED_SCORE_JSON: {...}` prints each score whose flag is true under the frozen Model B threshold.
   - `SUMMARY_JSON: {...}` is the final summary with `events`, `scores`, `flags`, `late`, `skipped`, and `elapsed_seconds`.

6. Clean up:
   - The real-Kafka demo creates unique `demo-events-*`, `demo-scores-*`, and `demo-late-events-*` topics and deletes them at the end of the run, including on failure.
   - The fake demo uses only in-memory topics and needs no broker cleanup.
   - Stop the local broker when it is no longer needed:

     ```powershell
     docker compose -f docker/docker-compose.yml down
     ```

## 2 Limits

- One laptop running Docker Desktop with one local single-node broker; informational demo only.
- One partition per topic and the current synchronous Kafka client design only.
- No SLA, latency guarantee, or throughput claim.
- Model B demo coverage is synthetic-only (`synthetic_ato`), using the frozen Model B artifact and threshold.
- Model A real-Kafka coverage is only the first 300,000 raw PaySim events (steps 1-15, emitted rows only), not full step 1-200 replay.
- The crash/restart test is a clean stop and replay test, not a kill-failover or exactly-once test.
- The demo reads the raw synthetic stream and writes only broker topics; it does not modify frozen models, feature tables, or raw data.
