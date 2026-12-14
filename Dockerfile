FROM python:3.13-slim
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY app ./app
COPY web ./web
COPY models ./models
# data/ is mounted at runtime (Cricsheet zips for replays + the live SQLite file)
ENV DATA_DIR=/app/data MODELS_DIR=/app/models DB_PATH=/app/data/live.sqlite LIVE_DISCOVERY=1
EXPOSE 8000
# ONE worker on purpose: the live poller and SSE subscribers live in this process's memory.
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
