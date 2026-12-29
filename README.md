# ChemECube — Real-Time *E. coli* Water Quality Prediction

Machine learning pipeline built for **ChemECube** that predicts ***E. coli* concentration (MPN/100 mL)** from water quality parameters (`pH`, `TDS / EC`, `Turbidity`, plus environmental context) using a **Random Forest Regressor**, synced live to a user interface via the **Google Sheets API**.

> **Note on sensors:** Because this prototype used low-cost live sensors for ChemECube, real-world readings can be noisy/unreliable compared to laboratory instruments. The pipeline includes a dummy sensor writer (`src/dummy_sensor_writer.py`) for testing the live Google Sheets sync.

## Repository Structure

```text
chemecube-ecoli-water-quality-ml/
├── src/
│   ├── train_model.py           # Trains Random Forest on water quality dataset & syncs results to Google Sheets
│   ├── predict_live.py          # Polls live sensor row from Google Sheets & writes E. coli prediction
│   └── dummy_sensor_writer.py   # Generates test sensor readings in Google Sheets
├── data/
│   ├── DATA WATER QUALITY-JOHOR.xlsx
│   └── service_account.json.example  # Template only (real key excluded from Git)
├── models/
│   └── ecoli_random_forest.pkl
├── figures/
│   ├── actual_vs_predicted.png
│   ├── feature_importance.png
│   └── residuals.png
└── docs/
    └── Prediction Model Database_ML.pdf
```

## Setup (Google Sheets API)

> **Security:** Never commit your real `service_account.json` to GitHub. It is intentionally excluded and listed in `.gitignore`.

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Place your Google Cloud service account key at `service_account.json` (or set `GOOGLE_SERVICE_ACCOUNT_FILE`).
3. Set your Google Sheet ID as an environment variable:
   ```bash
   # PowerShell
   $env:GOOGLE_SPREADSHEET_ID = "your_spreadsheet_id_here"
   ```
4. Run live prediction:
   ```bash
   python src/predict_live.py
   ```
5. (Optional) Simulate live sensor input in a separate terminal:
   ```bash
   python src/dummy_sensor_writer.py
   ```
