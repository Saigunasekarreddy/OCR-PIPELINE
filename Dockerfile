FROM python:3.10-slim

# Install system dependencies
RUN apt-get update && apt-get install -y \
    tesseract-ocr \
    libgl1 \
    && rm -rf /var/lib/apt/lists/*

# Set working directory
WORKDIR /app

# Copy requirements and install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt &&     python -m spacy download en_core_web_sm

# Copy OCR script
COPY ocr_pipeline.py .

# Default command
CMD ["python", "ocr_pipeline.py"]
