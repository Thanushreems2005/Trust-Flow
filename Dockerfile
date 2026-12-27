# Purpose: Build the hardened A13b/A25b TrustFlow scoring API image without baking data/ or models/ into the image.
# Inputs: requirements-api.txt for pinned Python dependencies, src/ for service code, configs/ for committed configs, and read-only models/data mounts at runtime.
# Outputs: A python:3.13-slim image running as non-root uid 10001 on 0.0.0.0:8000 with a /ready HEALTHCHECK and only /app/artifacts/api owned by the runtime user.
# How to run: docker build -t trustflow-api . then docker run --rm -p 8010:8000 -v <absolute path to models>:/app/models:ro -v <absolute path to data>:/app/data:ro -v trustflow-api-data:/app/artifacts/api -e TRUSTFLOW_API_KEY=<placeholder> -e TRUSTFLOW_JOURNAL_KEY=<placeholder> trustflow-api
# Used by: local container evaluation of the A13b/A25b API; no data/ or models/ contents are copied into the image.

# Use the requested slim Python 3.13 base image.
FROM python:3.13-slim

# Run the service from /app inside the container.
WORKDIR /app

# Create the fixed non-root uid 10001 and chown only the writable SQLite directory.
RUN groupadd --gid 10001 trustflow && useradd --uid 10001 --gid 10001 --no-create-home --shell /usr/sbin/nologin trustflow && mkdir -p /app/artifacts/api && chown -R 10001:10001 /app/artifacts/api

# Copy only pinned API dependency declarations first for layer caching.
COPY requirements-api.txt ./requirements-api.txt

# Install pinned API Python dependencies without caching wheel downloads.
RUN pip install --no-cache-dir -r requirements-api.txt

# Copy service and supporting source modules without any data or model artifacts.
COPY src ./src

# Copy committed configs needed for hold cuts, monitor baselines, and reason codes.
COPY configs ./configs

# Run all runtime requests and healthchecks as the fixed non-root uid and gid.
USER 10001:10001

# Document the uvicorn listening port inside the container.
EXPOSE 8000

# Call the open /ready endpoint with Python urllib because the slim image has no curl.
HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/ready', timeout=4).read()"

# Start the FastAPI app on all interfaces at port 8000.
CMD ["uvicorn", "src.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
