FROM python:3.10-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application
COPY data/ data/
COPY src/ src/

WORKDIR /app/src

# Expose port
EXPOSE 8000

# Run API
CMD ["python", "api.py"]