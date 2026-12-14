FROM python:3.11-slim

WORKDIR /app
ENV PYTHONUNBUFFERED=1 USE_TF=0 USE_TORCH=1

COPY requirements.txt requirements-local.txt ./
RUN pip install --no-cache-dir -r requirements-local.txt

COPY app ./app
COPY ui ./ui
COPY scripts ./scripts
COPY data/sample ./data/sample

EXPOSE 8000 8501

# Default: the API. docker-compose overrides the command for the UI.
CMD ["uvicorn", "app.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
