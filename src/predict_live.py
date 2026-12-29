# ================================================================
# E. coli Prediction Model + Live Google Sheets Sync
# ================================================================

import os
import time
import datetime
from pathlib import Path

import gspread
import joblib
import numpy as np
from google.oauth2.service_account import Credentials

# ------------------------------------------------
# Google Sheets + Model Configuration
# ------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent.parent
SERVICE_ACCOUNT_FILE = os.getenv(
    "GOOGLE_SERVICE_ACCOUNT_FILE",
    str(BASE_DIR / "service_account.json"),
)
SPREADSHEET_ID = os.getenv("GOOGLE_SPREADSHEET_ID", "YOUR_SPREADSHEET_ID_HERE")
MODEL_PATH = BASE_DIR / "models" / "ecoli_random_forest.pkl"

SENSOR_SHEET = "SensorInputData"
PREDICT_SHEET = "PredictionResult"

SCOPES = ["https://www.googleapis.com/auth/spreadsheets"]
creds = Credentials.from_service_account_file(SERVICE_ACCOUNT_FILE, scopes=SCOPES)
client = gspread.authorize(creds)

# ------------------------------------------------
# Open Sheets
# ------------------------------------------------
sensor_ws = client.open_by_key(SPREADSHEET_ID).worksheet(SENSOR_SHEET)

try:
    predict_ws = client.open_by_key(SPREADSHEET_ID).worksheet(PREDICT_SHEET)
except gspread.exceptions.WorksheetNotFound:
    sh = client.open_by_key(SPREADSHEET_ID)
    predict_ws = sh.add_worksheet(title=PREDICT_SHEET, rows=2, cols=6)

# ------------------------------------------------
# Load Trained Random Forest Model
# ------------------------------------------------
print("Loading trained E. coli Random Forest model...")
model = joblib.load(MODEL_PATH)
print("Model loaded successfully.\n")

# ------------------------------------------------
# Set up header in PredictionResult
# ------------------------------------------------
headers = [
    "Timestamp",
    "pH",
    "TDS (ppm)",
    "Turbidity (NTU)",
    "Predicted E.coli (MPN/100mL)",
]
existing_headers = predict_ws.row_values(1)

if existing_headers != headers:
    predict_ws.update("A1:E1", [headers])

# ------------------------------------------------
# Continuous Prediction Loop
# ------------------------------------------------
print("Monitoring sensor data and predicting E. coli... (Ctrl + C to stop)\n")

while True:
    try:
        # Get the latest sensor readings (Row 2)
        sensor_values = sensor_ws.row_values(2)

        # Validate data
        if len(sensor_values) < 4:
            print("Waiting for complete sensor data...")
            time.sleep(5)
            continue

        _, ph, tds, turbidity = sensor_values[:4]
        ph = float(ph)
        tds = float(tds)
        turbidity = float(turbidity)

        # Prepare input vector matching model training features:
        # [T (°C), EC (µS/cm), pH, Turbidity (NTU), Precipitation, UV]
        # Missing variables (T, Precipitation, UV) use fixed defaults
        X_input = np.array([[25, tds, ph, turbidity, 0, 5]])

        # Predict
        ecoli_pred = round(float(model.predict(X_input)[0]), 2)

        # Timestamp and record
        timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        output_row = [timestamp, ph, tds, turbidity, ecoli_pred]

        # Update fixed row (A2:E2)
        predict_ws.update("A2:E2", [output_row])
        print(
            f"{timestamp} | pH={ph:.2f}, TDS={tds:.1f}, Turb={turbidity:.2f} "
            f"-> Pred E. coli={ecoli_pred} MPN/100mL"
        )

        time.sleep(5)

    except KeyboardInterrupt:
        print("\nPrediction stopped by user.")
        break
    except Exception as e:
        print(f"Error: {e}")
        time.sleep(10)
