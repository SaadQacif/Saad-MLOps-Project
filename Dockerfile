# Three images from one file: `--target api` for the service, `--target app` for the web app and
# `--target mlflow` for the server that shows the experiments.
# MODEL names the model of the service. It comes from the registry, which `python -m potato_leaf.release propose`
# fills, together with the record of its release. The web app holds no model and asks the service.
ARG PYTHON=python:3.12-slim@sha256:df5f432ededef71dda688441d1e57f631b2427541ac6cce5cf65da41745d3f76

FROM ${PYTHON} AS build
WORKDIR /srv
ENV UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never UV_NO_CACHE=1
RUN pip install --no-cache-dir uv==0.11.32
COPY pyproject.toml uv.lock README.md LICENSE NOTICE ./
COPY src ./src

# uv installs the exact files named in uv.lock and compares their checksums
FROM build AS build-api
RUN uv sync --frozen --no-editable --extra serve

FROM build AS build-app
RUN uv sync --frozen --no-editable --extra app

FROM build AS build-mlflow
RUN uv sync --frozen --no-editable --extra track

FROM ${PYTHON} AS base
WORKDIR /srv
ENV PATH=/srv/.venv/bin:$PATH PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 POTATO_LEAF_ROOT=/srv
# one thread per matrix product; the requests themselves run in parallel
ENV OPENBLAS_NUM_THREADS=1
LABEL org.opencontainers.image.source=https://github.com/SaadQacif/Saad-MLOps-Project \
      org.opencontainers.image.licenses=Apache-2.0
RUN useradd --uid 10001 --no-create-home leaf && mkdir log data && chown leaf log data
COPY params.yaml ./
USER 10001

FROM base AS mlflow
COPY --from=build-mlflow /srv/.venv ./.venv
ENV HOME=/tmp MLFLOW_DISABLE_TELEMETRY=true MLFLOW_SERVER_ENABLE_JOB_EXECUTION=false
EXPOSE 5000
HEALTHCHECK CMD ["python", "-c", "import urllib.request as u; u.urlopen('http://localhost:5000/health')"]
CMD ["mlflow", "server", "--host=0.0.0.0", "--port=5000", "--workers=1", \
     "--backend-store-uri=sqlite:////srv/data/mlflow.db", "--artifacts-destination=/srv/data/artifacts"]

FROM base AS app
COPY --from=build-app /srv/.venv ./.venv
COPY src/potato_leaf/app.py ./app.py
ENV HOME=/tmp
EXPOSE 8501
HEALTHCHECK CMD ["python", "-c", "import urllib.request as u; u.urlopen('http://localhost:8501/_stcore/health')"]
CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0", "--server.maxUploadSize=15", \
     "--browser.gatherUsageStats=false"]

FROM base AS api
# the code and the model that this image holds
LABEL org.opencontainers.image.licenses="Apache-2.0 AND CC-BY-SA-3.0"
COPY --from=build-api /srv/.venv ./.venv
ENV POTATO_LEAF_LOG=/srv/log/predictions.jsonl POTATO_LEAF_ADMIN_PORT=9000
# the C library gives blocks above 1 MB back at once; otherwise each thread keeps the memory of its largest photograph
ENV MALLOC_MMAP_THRESHOLD_=1048576
EXPOSE 8000 9000
HEALTHCHECK CMD ["python", "-c", "import urllib.request as u; u.urlopen('http://localhost:9000/health')"]
# one process with threads, so that /metrics counts every request and the monitor sees every photograph
CMD ["gunicorn", "--bind=0.0.0.0:8000", "--workers=1", "--threads=16", "--worker-class=potato_leaf.server.Worker", \
     "--worker-tmp-dir=/dev/shm", "--no-control-socket", \
     "potato_leaf.api:create_app()"]
ARG MODEL
# the service compares this name with the model it finds and does not start with another one
ENV POTATO_LEAF_MODEL=${MODEL}
COPY registry/models/${MODEL:?} ./artifacts/bundle
# with POTATO_LEAF_SCOPE=field, the service starts only if this record releases the model for the field
COPY registry/served.json ./artifacts/release.json
