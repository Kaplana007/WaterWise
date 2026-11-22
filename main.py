from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import pandas as pd

app = FastAPI(
    title="WaterWise Water Safety Prediction API",
    description="Predict whether water is safe based on contaminant measurements",
    version="1.0"
)

# Load saved model
model = joblib.load("waterwise_model.pkl")

# Load feature names
feature_names = joblib.load("feature_names.pkl")


# Input data structure
class WaterData(BaseModel):

    aluminium: float
    ammonia: float
    arsenic: float
    barium: float
    cadmium: float
    chloramine: float
    chromium: float
    copper: float
    flouride: float
    bacteria: float
    viruses: float
    lead: float
    nitrates: float
    nitrites: float
    mercury: float
    perchlorate: float
    radium: float
    selenium: float
    silver: float
    uranium: float


# Home route
@app.get("/")
def home():
    return {
        "message": "Welcome to WaterWise Water Safety Prediction API"
    }


# Prediction route
@app.post("/predict")
def predict_water_safety(data: WaterData):

    # Convert input to dictionary
    input_data = data.model_dump()

    # Arrange input features in model's original order
    input_df = pd.DataFrame(
        [input_data],
        columns=feature_names
    )

    # Make prediction
    prediction = model.predict(input_df)[0]

    # Convert prediction to readable output
    if prediction == 1:
        result = "Safe"
    else:
        result = "Unsafe"

    return {
        "prediction": int(prediction),
        "water_status": result
    }