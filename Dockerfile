FROM python:3.12-slim-bookworm AS base
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
WORKDIR /app
ARG TORCH_INDEX=cpu
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt && pip install --no-cache-dir torch==2.8.0 --index-url https://download.pytorch.org/whl/${TORCH_INDEX}
COPY models models
COPY evaluation evaluation
COPY training training
COPY backend backend
CMD ["python","-m","uvicorn","backend.main:app","--host","0.0.0.0","--port","8000"]
FROM base AS tests
RUN playwright install --with-deps chromium --only-shell
COPY tests tests
CMD ["python","-m","pytest","-q","tests"]
FROM base AS server
