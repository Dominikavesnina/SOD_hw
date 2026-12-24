FROM python:3.12-slim

WORKDIR /app

ENV PYTHONUNBUFFERED=1

COPY requirements-docker.txt .
RUN pip install --no-cache-dir -r requirements-docker.txt

# Копируем только код: data/ подключается как volume, .env не нужен
COPY src/clean.py src/clean.py

CMD ["python", "src/clean.py"]