FROM python:3.11-slim

RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir \
        "mlflow==2.16.2" \
        "sqlalchemy>=2.0.38,<2.1" \
        "psycopg2-binary==2.9.10" \
        "boto3==1.35.36"

EXPOSE 5000
