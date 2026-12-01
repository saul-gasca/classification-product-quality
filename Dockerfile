FROM python:3.11-slim

WORKDIR /app

COPY requirements-serving.txt .
RUN python -m pip install --no-cache-dir -r requirements-serving.txt

COPY src/app.py src/app.py
COPY artifacts/wine_quality_model.joblib artifacts/wine_quality_model.joblib

EXPOSE 8000

CMD ["python", "-m", "uvicorn", "src.app:app", "--host", "0.0.0.0", "--port", "8000"]