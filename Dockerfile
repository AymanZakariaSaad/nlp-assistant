FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY requirements-light.txt ./requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

ENV PORT=8080
EXPOSE 8080

# Railway injects $PORT; the shell form lets it expand.
CMD gunicorn -w 1 -k gthread --threads 4 --timeout 300 --bind 0.0.0.0:${PORT} app:app
