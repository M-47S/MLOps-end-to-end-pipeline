FROM python:3.13-slim

# Ставим git для DVC
RUN apt-get update && apt-get install -y --no-install-recommends git && rm -rf /var/lib/apt/lists/*

WORKDIR /project

# Копируем только requirements и ставим их
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt