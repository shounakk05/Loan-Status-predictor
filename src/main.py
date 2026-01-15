from fastapi import FastAPI, HTTPException
import joblib
import pandas as pd
from .schemas import InputVerify
from contextlib import asynccontextmanager

ml_models = {}

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load model pipeline
    try:
        ml_models['pipeline'] = joblib.load('models/loan_status_model.joblib')
        print("Model pipeline loaded.")
    except Exception as e:
        print(f"Loading Error: {e}")
    yield
    ml_models.clear()

app = FastAPI(lifespan = lifespan)

@app.post("/predict")
def predict_loan_status(input_data: InputVerify):
    try:
        input_df = pd.DataFrame([input_data.model_dump()])
        prediction = ml_models["pipeline"].predict(input_df)
        return {
            "Loan_Status": "Approved" if prediction[0] == 1 else "Not Approved",
            "status": "success"
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    