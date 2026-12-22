# Backend only. The frontend is a static site on Vercel.
FROM python:3.13-slim

# LightGBM needs the OpenMP runtime.
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*

WORKDIR /srv
COPY pyproject.toml README.md ./
COPY src ./src
COPY app ./app
COPY data/processed ./data/processed
COPY reports ./reports
RUN pip install --no-cache-dir -e ".[app]" && useradd --create-home web && chown -R web data

USER web
ENV PYTHONUNBUFFERED=1
# Render sets PORT.
CMD ["sh", "-c", "exec uvicorn app.api.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
