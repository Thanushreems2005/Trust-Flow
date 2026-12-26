# Purpose: Build the A13b TrustFlow scoring API image without baking data/ or models/ into the image.
# Inputs: requirements-api.txt for pinned Python dependencies, src/ for service code, and configs/ for committed configs; models are mounted read-only at runtime.
# Outputs: A python:3.13-slim image that runs uvicorn on 0.0.0.0:8000; models (and data needed for the Model B SHAP background) are mounted read-only at runtime.
# How to run: docker build -t trustflow-api . then docker run -p 8000:8000 -v models:/app/models:ro -v data:/app/data:ro trustflow-api
# Used by: local container evaluation of the A13b API; no data/ or models/ contents are copied into the image.

# Use the requested slim Python 3.13 base image.
FROM python:3.13-slim

# Run the service from /app inside the container.
WORKDIR /app

# Copy only pinned API dependency declarations first for layer caching.
COPY requirements-api.txt ./requirements-api.txt

# Install pinned API Python dependencies without caching wheel downloads.
RUN pip install --no-cache-dir -r requirements-api.txt

# Copy service and supporting source modules without any data or model artifacts.
COPY src ./src

# Copy committed configs needed for hold cuts, monitor baselines, and reason codes.
COPY configs ./configs

# Document the uvicorn listening port inside the container.
EXPOSE 8000

# Start the FastAPI app on all interfaces at port 8000.
CMD ["uvicorn", "src.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
