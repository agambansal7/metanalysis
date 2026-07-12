FROM python:3.12-slim

# System deps: poppler (pdf2image), tesseract (OCR), build tools for scientific wheels.
RUN apt-get update && apt-get install -y --no-install-recommends \
        poppler-utils tesseract-ocr gcc g++ libpq-dev \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt \
    && pip install --no-cache-dir "psycopg2-binary>=2.9" "celery>=5.3" "redis>=5.0" \
       "PyJWT>=2.8" bcrypt

COPY . .

EXPOSE 8000

# Default command runs the web server; the worker service overrides this in compose.
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
