# Use an official Python runtime as a parent image
FROM python:3.10-slim

# Set the working directory in the container
WORKDIR /app

# Copy the requirements file into the container
COPY requirements.txt .

# Install dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy the application code
COPY app.py .
COPY model.joblib .
COPY templates templates

# Command to run the uvicorn server
# Railway injects the PORT environment variable
CMD uvicorn app:app --host 0.0.0.0 --port ${PORT:-8000}
