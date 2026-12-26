FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt .
# CPU-only torch: the CUDA wheels are multi-GB and compose doesn't pass a GPU through
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --default-timeout=300 torch==2.14.0 --index-url https://download.pytorch.org/whl/cpu \
    && pip install --default-timeout=300 -r requirements.txt
COPY . .
RUN chmod +x entrypoint.sh
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
