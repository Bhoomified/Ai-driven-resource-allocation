FROM python:3.11-slim

WORKDIR /srv
COPY requirements.txt .
RUN --mount=type=secret,id=ca if [ -f /run/secrets/ca ]; then export PIP_CERT=/run/secrets/ca; fi && pip install --no-cache-dir -r requirements.txt
COPY replay.py .

EXPOSE 9100
ENTRYPOINT ["python", "-u", "replay.py"]
