# Stage 1: Build the React frontend
FROM node:20-slim AS frontend-build
WORKDIR /app/frontend
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

# Stage 2: Pre-convert model to sharded fp16 (build-time only)
FROM python:3.11-slim AS model-convert
RUN pip install --no-cache-dir torch --extra-index-url https://download.pytorch.org/whl/cpu && \
    pip install --no-cache-dir transformers safetensors pillow
COPY scripts/convert_model.py /convert_model.py
RUN python /convert_model.py

# Stage 3: Python backend + built frontend + pre-converted model
FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY backend/requirements.txt /app/backend/requirements.txt
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r /app/backend/requirements.txt && \
    apt-get purge -y --auto-remove build-essential && \
    rm -rf /root/.cache

COPY backend/ /app/backend/
COPY src/ /app/src/
COPY scripts/ /app/scripts/
COPY --from=frontend-build /app/frontend/dist /app/frontend/dist
COPY --from=model-convert /app/models/vit_fp16 /app/models/vit_fp16

# Minimize memory for 512MB Render free tier
ENV MALLOC_ARENA_MAX=2
ENV OMP_NUM_THREADS=1
ENV MKL_NUM_THREADS=1
ENV OPENBLAS_NUM_THREADS=1
ENV TORCH_NUM_THREADS=1
ENV LOW_MEMORY_MODE=true

EXPOSE 8000

CMD ["uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "8000"]
