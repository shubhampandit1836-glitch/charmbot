# Use a clean, production-grade Python image
FROM python:3.11-slim

# Copy the uv binary directly from the official image for fast installation
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

# Set working directory inside the container
WORKDIR /app

# Copy dependency specifications first to optimize Docker layer caching
COPY requirements.txt ./

# Install dependencies directly into the system environment of the container
RUN uv pip install --system --no-cache -r requirements.txt

# Copy the rest of your application code
COPY . .

# Expose FastAPI's default port
EXPOSE 8000

# Run Uvicorn asynchronously targeting the FastAPI instance inside app.py
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]