FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    TOKEN_PATH=/data/tokens.json \
    DB_PATH=/data/agent_state.db \
    LOG_PATH=/data/agent.log

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY main.py .
COPY src/ ./src/
COPY scripts/ ./scripts/

# Persistent directory for tokens.json, agent_state.db, and agent.log.
# Generate tokens.json locally once via interactive OAuth, place it in your
# host volume directory, and mount it to /data (e.g., -v ./data:/data).
RUN mkdir -p /data
VOLUME ["/data"]

CMD ["python", "-u", "main.py"]
