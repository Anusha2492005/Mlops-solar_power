
import joblib
import pandas as pd

from fastapi import FastAPI, HTTPException

app = FastAPI(title="Solar Power Classification API")

model = joblib.load("best_model.pkl")

@app.get("/")
def home():
    return {
        "message": "Solar Power Classification API is running"
    }

@app.post("/predict")
def predict(data: dict):

    try:
        df = pd.DataFrame([data])

        prediction = model.predict(df)[0]

        return {
            "prediction": str(prediction)
        }

    except Exception as e:
        raise HTTPException(
            status_code=400,
            detail=str(e)
        )
