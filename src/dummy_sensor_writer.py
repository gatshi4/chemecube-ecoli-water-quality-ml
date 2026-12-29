# ================================================================
# Dummy Sensor Data Writer (for testing Google Sheets live sync)
# ================================================================

import os
import random
import time
import datetime
from pathlib import Path

import gspread
from google.oauth2.service_account import Credentials

# ================================================================
# Google Sheets Authentication
# ================================================================
BASE_DIR = Path(__file__).resolve().parent.parent
SERVICE_ACCOUNT_FILE = os.getenv(
    "GOOGLE_SERVICE_ACCOUNT_FILE",
    str(BASE_DIR / "service_account.json"),
)
SPREADSHEET_ID = os.getenv("GOOGLE_SPREADSHEET_ID", "YOUR_SPREADSHEET_ID_HERE")
SHEET_NAME = "SensorInputData"

SCOPES = ["https://www.googleapis.com/auth/spreadsheets"]
creds = Credentials.from_service_account_file(SERVICE_ACCOUNT_FILE, scopes=SCOPES)
client = gspread.authorize(creds)

# ================================================================
# Open or Create the Sheet
# ================================================================
try:
    sheet = client.open_by_key(SPREADSHEET_ID).worksheet(SHEET_NAME)
except gspread.exceptions.WorksheetNotFound:
    sh = client.open_by_key(SPREADSHEET_ID)
    sheet = sh.add_worksheet(title=SHEET_NAME, rows=2, cols=4)

# ================================================================
# Ensure Headers Exist
# ================================================================
headers = ["Timestamp", "pH", "TDS (ppm)", "Turbidity (NTU)"]
existing_headers = sheet.row_values(1)

if existing_headers != headers:
    sheet.update("A1:D1", [headers])


# ================================================================
# Dummy Sensor Data Generator
# ================================================================
def generate_sensor_data():
    ph = round(random.uniform(6.5, 8.5), 2)
    tds = round(random.uniform(50, 600), 1)
    turbidity = round(random.uniform(0, 50), 2)
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    return [timestamp, ph, tds, turbidity]


# ================================================================
# Continuous Update (Overwrite Same Data Row)
# ================================================================
print("Continuously updating dummy sensor data... (Ctrl + C to stop)\n")

while True:
    try:
        data = generate_sensor_data()
        sheet.update("A2:D2", [data])  # always overwrite row 2
        print(f"Updated: {data}")
        time.sleep(5)  # update interval (seconds)
    except KeyboardInterrupt:
        print("\nStopped by user.")
        break
    except Exception as e:
        print(f"Error: {e}")
        time.sleep(10)
