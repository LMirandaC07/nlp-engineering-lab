FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
COPY data ./data
COPY frontend ./frontend
RUN pip install --no-cache-dir .
COPY artifacts ./artifacts
EXPOSE 8000
CMD ["sh", "-c", "uvicorn nlp_lab.api:app --host 0.0.0.0 --port ${PORT:-8000}"]
