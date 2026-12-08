FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src \
    TRACTION_RAG_DB=/app/data/traction_power_rag.sqlite3 \
    TRACTION_RAG_POLICY=/app/configs/traction_rag_policy.json \
    TRACTION_RAG_SEED=/app/configs/substation_sop_seed.json

WORKDIR /app

COPY pyproject.toml requirements.txt ./
COPY configs ./configs
COPY sample_data ./sample_data
COPY src ./src
COPY tests ./tests

RUN mkdir -p /app/data

EXPOSE 8000

CMD ["python3", "-m", "traction_power_rag.server", "--host", "0.0.0.0", "--port", "8000"]
