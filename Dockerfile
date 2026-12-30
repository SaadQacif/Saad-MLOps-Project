# Two images from one file: `--target api` for the service and `--target app` for the web app.
# The build expects artifacts/bundle, which `dvc repro` writes.
FROM python:3.12-slim AS base
WORKDIR /srv
ENV PYTHONUNBUFFERED=1 POTATO_LEAF_ROOT=/srv POTATO_LEAF_LOG=/srv/log/predictions.jsonl
COPY pyproject.toml README.md params.yaml ./
COPY src ./src
COPY artifacts/bundle ./artifacts/bundle
RUN useradd --uid 10001 leaf && mkdir log && chown leaf log

FROM base AS app
RUN pip install --no-cache-dir ".[app]"
USER leaf
EXPOSE 8501
HEALTHCHECK CMD ["python", "-c", "import urllib.request as u; u.urlopen('http://localhost:8501/_stcore/health')"]
CMD ["streamlit", "run", "src/potato_leaf/app.py", "--server.port=8501", "--server.address=0.0.0.0", "--browser.gatherUsageStats=false"]

FROM base AS api
RUN pip install --no-cache-dir ".[serve]"
USER leaf
EXPOSE 8000
HEALTHCHECK CMD ["python", "-c", "import urllib.request as u; u.urlopen('http://localhost:8000/health')"]
# one process with threads, so that /metrics counts every request
CMD ["gunicorn", "--bind=0.0.0.0:8000", "--workers=1", "--threads=4", "potato_leaf.api:create_app()"]
