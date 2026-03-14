# Iris Classification MLOps Project

This project implements an end-to-end Machine Learning pipeline for Iris flower classification, featuring a polished web interface, experiment tracking with MLflow, and containerization with Docker.

![Web UI](file:///C:/Users/divya/.gemini/antigravity/brain/c70ba783-5f2e-4bc8-aaa0-8c63b40db4e1/iris_predictor_ui_1773452551206.png)

## Features

- **Random Forest Model**: High-accuracy classification trained on the classic Iris dataset.
- **FastAPI Web UI**: A modern, dark-themed responsive interface for real-time predictions.
- **MLflow Tracking**: Experiment logging, parameter tracking, and model versioning.
- **Dockerized**: Easy deployment on platforms like Railway, AWS, or GCP.

## Project Structure

- `app.py`: FastAPI application serving both the HTML UI and a REST API.
- `train.py`: Script to train the model and log experiments to MLflow.
- `templates/`: HTML templates for the web interface.
- `Dockerfile`: Configuration for containerizing the application.
- `requirements.txt`: Python dependencies.

## Local Development

### 1. Setup Environment
```bash
pip install -r requirements.txt
```

### 2. Train the Model
```bash
python train.py
```
This trains the model, saves `model.joblib`, and logs the run to the `mlruns` directory.

### 3. Run the Application
```bash
uvicorn app:app --reload
```
Visit `http://127.0.0.1:8000` in your browser to interact with the UI.

## Deployment

The project includes a `Dockerfile` that uses the official `python:3.10-slim` image. It is pre-configured to work with **Railway's** automatic port injection.

To deploy:
1. Push this repository to GitHub.
2. Link the repository to your Railway project.
3. Railway will build and deploy the container automatically.

## API Documentation

FastAPI automatically generates interactive API docs. Once the app is running, visit:
- Swagger UI: `http://127.0.0.1:8000/docs`
- ReDoc: `http://127.0.0.1:8000/redoc`
