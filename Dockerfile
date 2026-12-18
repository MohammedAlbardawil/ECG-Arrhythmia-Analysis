# syntax=docker/dockerfile:1
# ECG arrhythmia dashboard.
#
#   docker build -t ecg-dashboard .
#   docker run --rm -p 8501:8501 ecg-dashboard     # then open http://localhost:8501
#
# The build downloads the MIT-BIH Arrhythmia Database from PhysioNet (about 90 MB)
# and trains the default classifier on DS1, so the image runs offline.

ARG PYTHON_IMAGE=python:3.12-slim

# --- Base: the package and its dashboard dependencies --------------------------
FROM ${PYTHON_IMAGE} AS base
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    ECG_DATA_ROOT=/app/data
WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install ".[dashboard]"

# --- Builder: download the data and train the default model --------------------
FROM base AS builder
COPY scripts ./scripts
RUN ecg-download \
    && python scripts/build_features.py \
    && python scripts/train_classifier.py --configs hgb_reference_relative --results /tmp/results

# --- Runtime --------------------------------------------------------------------
FROM base AS runtime
RUN useradd --create-home --uid 1000 ecg
COPY app ./app
COPY .streamlit ./.streamlit
COPY --from=builder /app/data/mitdb ./data/mitdb
COPY --from=builder /app/models/hgb_reference_relative.joblib ./models/
USER ecg
EXPOSE 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health', timeout=4)"
# browser.serverAddress stops Streamlit looking up the machine's external IP at startup.
CMD ["streamlit", "run", "app/dashboard.py", "--server.address=0.0.0.0", "--server.port=8501", \
     "--browser.serverAddress=localhost"]
