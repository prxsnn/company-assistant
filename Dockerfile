FROM python:3.13-slim

RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml ./
COPY src ./src
RUN pip install --no-cache-dir -e .
COPY access ./access

# The index is built at the first start and kept in the volume.
RUN useradd --create-home app && mkdir /state && chown app /state
USER app
ENV INDEX=/state/index HF_HOME=/state/models AUDIT_LOG=/state/audit.jsonl DOCUMENTS=30000 PORT=8000
VOLUME /state
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=600s \
    CMD python -c "import os,urllib.request as u; u.urlopen(f'http://127.0.0.1:{os.environ[\"PORT\"]}/health')"
CMD ["sh", "-c", "[ -d $INDEX ] || python -m company_assistant.build --out $INDEX --documents $DOCUMENTS; \
exec uvicorn company_assistant.app:from_environment --factory --host 0.0.0.0 --port $PORT"]
