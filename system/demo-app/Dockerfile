FROM python:3.11-slim
WORKDIR /srv
COPY requirements.txt .
RUN --mount=type=secret,id=ca if [ -f /run/secrets/ca ]; then export PIP_CERT=/run/secrets/ca; fi && pip install --no-cache-dir -r requirements.txt
COPY --chown=nobody main.py .
ENV WORK_MS=60 STARTUP_DELAY=20
EXPOSE 8080
USER nobody
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8080", "--no-access-log"]
