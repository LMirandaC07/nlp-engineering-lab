FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app
RUN groupadd --system app && useradd --system --gid app --create-home app
COPY pyproject.toml README.md ./
COPY src ./src
COPY data ./data
COPY frontend ./frontend
RUN pip install --no-cache-dir .
COPY artifacts ./artifacts
RUN chown -R app:app /app
USER app
EXPOSE 8000
CMD ["sh", "-c", "uvicorn nlp_lab.api:app --host 0.0.0.0 --port ${PORT:-8000}"]
