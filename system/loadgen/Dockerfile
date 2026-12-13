FROM python:3.11-slim

WORKDIR /srv
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY replay.py .

EXPOSE 9100
ENTRYPOINT ["python", "-u", "replay.py"]
