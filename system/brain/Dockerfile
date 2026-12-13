# Build from the repo root:  docker build -f system/brain/Dockerfile -t kubecast-brain:dev .
FROM python:3.11-slim
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
WORKDIR /srv
COPY system/brain/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY kubecast ./kubecast
COPY configs ./configs
COPY models/lightgbm/src ./models/lightgbm/src
COPY system/brain ./system/brain
COPY system/dashboard ./system/dashboard
COPY data/processed ./data/processed
COPY results/phase2/models/lightgbm_v2_global ./results/phase2/models/lightgbm_v2_global
COPY results/phase2/leaderboard.json ./results/phase2/leaderboard.json
ENV MODE=replay PYTHONUNBUFFERED=1
EXPOSE 8000
USER nobody
WORKDIR /srv/system/brain
CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "8000"]
