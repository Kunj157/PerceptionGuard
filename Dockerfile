FROM python:3.10-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    wget \
    && rm -rf /var/lib/apt/lists/*

COPY requirements/dashboard.txt requirements.txt
RUN pip install --no-cache-dir --require-hashes -r requirements.txt

COPY src/ src/
COPY ci/ ci/
COPY scripts/ scripts/
COPY tests/ tests/
COPY pyproject.toml .
COPY README.md .

RUN mkdir -p data models

EXPOSE 8501

CMD ["streamlit", "run", "src/app.py", "--server.port=8501", "--server.address=0.0.0.0"]
