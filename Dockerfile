# Imagen de la API de consulta. Solo instala el extra [api]: sin lightgbm, sklearn ni mlflow.
# Los datos (tabla precalculada y seudonimizada) se montan como volumen de solo lectura.
#
#   docker build -t riesgo-contratos-api .
#   docker run --rm -p 8000:8000 -v "$PWD/data/serving:/data/serving:ro" riesgo-contratos-api

FROM python:3.12-slim AS build
WORKDIR /src
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip wheel --no-cache-dir --wheel-dir /wheels ".[api]"

FROM python:3.12-slim
RUN useradd --create-home --uid 10001 app
COPY --from=build /wheels /wheels
RUN pip install --no-cache-dir /wheels/* && rm -rf /wheels
USER app
WORKDIR /home/app
ENV RC_DATA_DIR=/data \
    PYTHONUNBUFFERED=1
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)"
CMD ["uvicorn", "riesgo_contratos.api:app", "--host", "0.0.0.0", "--port", "8000"]
