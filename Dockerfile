FROM python:3.11-slim

WORKDIR /app

# Install dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application
COPY app.py .
COPY faq.txt .
COPY backend/ backend/

# Expose Gradio default port
EXPOSE 7860

CMD ["python", "app.py"]
