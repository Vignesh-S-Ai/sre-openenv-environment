FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

ENV PYTHONUNBUFFERED=1

# IMPORTANT: Use correct port for HF
EXPOSE 7860

# Run FastAPI with uvicorn (BEST PRACTICE)
CMD ["uvicorn", "server.app:app", "--host", "0.0.0.0", "--port", "7860"]