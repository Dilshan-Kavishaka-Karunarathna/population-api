from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import tensorflow as tf
import numpy as np

# Load trained model
model = tf.keras.models.load_model("population_model.h5", compile=False)

# Create app
app = FastAPI()

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],   # Allow all origins (for testing). You can restrict later.
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Define the output columns (must match your CSV order)
OUTPUT_COLUMNS = [
    "Buddhism_Male",
    "Buddhism_Female",
    "Islam_Male",
    "Islam_Female",
    "Hinduism_Male",
    "Hinduism_Female",
    "Christianity_Male",
    "Christianity_Female"
]

@app.get("/predict")
def predict(year: int):
    try:
        # Convert year into input shape
        input_data = np.array([[year]], dtype=np.float32)

        # Model prediction
        prediction = model.predict(input_data)[0]

        # Build result dictionary
        result = {"birth_year": year}
        for i, col in enumerate(OUTPUT_COLUMNS):
            # round the numbers to avoid long decimals
            result[col] = float(round(prediction[i], 2))

        return result

    except Exception as e:
        return {"error": str(e)}
