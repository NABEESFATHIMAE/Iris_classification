from fastapi import FastAPI, HTTPException, Request, Form
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel
import joblib
import pandas as pd
import numpy as np
import logging
import os

app = FastAPI(title="Iris Classification API")

# Setup templates
templates = Jinja2Templates(directory="templates")

# Setup simple logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Load model
try:
    model_path = "model.joblib"
    if os.path.exists(model_path):
        model = joblib.load(model_path)
        logger.info("Model loaded successfully.")
    else:
        model = None
        logger.warning(f"Model file {model_path} not found.")
except Exception as e:
    model = None
    logger.error(f"Error loading model: {e}")

class IrisFeatures(BaseModel):
    sepal_length: float
    sepal_width: float
    petal_length: float
    petal_width: float

@app.get("/", response_class=HTMLResponse)
async def read_root(request: Request):
    return templates.TemplateResponse("index.html", {"request": request, "prediction_text": None, "status": "Ready" if model else "Model Missing"})

@app.post("/", response_class=HTMLResponse)
async def predict_form(
    request: Request,
    sepal_length: float = Form(...),
    sepal_width: float = Form(...),
    petal_length: float = Form(...),
    petal_width: float = Form(...)
):
    if model is None:
        return templates.TemplateResponse("index.html", {"request": request, "prediction_text": "Error: Model not loaded."})

    try:
        data = np.array([[sepal_length, sepal_width, petal_length, petal_width]])
        feature_names = ['sepal length (cm)', 'sepal width (cm)', 'petal length (cm)', 'petal width (cm)']
        df = pd.DataFrame(data, columns=feature_names)
        
        prediction = model.predict(df)
        class_names = ['setosa', 'versicolor', 'virginica']
        predicted_class = class_names[int(prediction[0])]
        
        return templates.TemplateResponse("index.html", {
            "request": request, 
            "prediction_text": f"Predicted Flower: {predicted_class.capitalize()}"
        })
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        return templates.TemplateResponse("index.html", {"request": request, "prediction_text": f"Error: {str(e)}"})

@app.post("/predict")
def predict_api(features: IrisFeatures):
    if model is None:
        raise HTTPException(status_code=503, detail="Model not initialized. Run train.py first.")
    
    data = np.array([[
        features.sepal_length,
        features.sepal_width,
        features.petal_length,
        features.petal_width
    ]])
    
    feature_names = ['sepal length (cm)', 'sepal width (cm)', 'petal length (cm)', 'petal width (cm)']
    df = pd.DataFrame(data, columns=feature_names)
    
    prediction = model.predict(df)
    class_names = ['setosa', 'versicolor', 'virginica']
    predicted_class = class_names[int(prediction[0])]
    
    return {
        "prediction": int(prediction[0]),
        "predicted_class": predicted_class
    }
