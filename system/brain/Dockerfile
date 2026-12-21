# Build from the repo root:  docker build -f system/brain/Dockerfile -t kubecast-brain:dev .
FROM python:3.11-slim
WORKDIR /srv
COPY phase3/requirements.txt .
RUN --mount=type=secret,id=ca if [ -f /run/secrets/ca ]; then export PIP_CERT=/run/secrets/ca; fi && pip install --no-cache-dir -r requirements.txt
COPY --chown=nobody phase3 ./phase3
COPY --chown=nobody results/phase3/dashboard.html ./results/phase3/dashboard.html
USER nobody
EXPOSE 8000
CMD ["uvicorn","phase3.api:app","--host","0.0.0.0","--port","8000"]
