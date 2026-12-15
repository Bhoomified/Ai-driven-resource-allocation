FROM python:3.11-slim
WORKDIR /srv
COPY system/operator/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY --chown=nobody system/operator/operator.py ./controller.py
USER nobody
CMD ["python", "-u", "controller.py"]
