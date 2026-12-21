FROM python:3.11-slim
WORKDIR /srv
COPY system/operator/requirements.txt .
RUN --mount=type=secret,id=ca if [ -f /run/secrets/ca ]; then export PIP_CERT=/run/secrets/ca; fi && pip install --no-cache-dir -r requirements.txt
COPY --chown=nobody system/operator/operator.py ./controller.py
USER nobody
CMD ["python", "-u", "controller.py"]
