# ðŸ§  E. coli Random Forest Training Model + GSheet Sync (Enhanced)
# ===============================================================

# --- Step 1: Import libraries ---
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import matplotlib.pyplot as plt
import joblib
import os
import gspread
from google.oauth2.service_account import Credentials
from datetime import datetime

# --- Step 2: Google Sheets & Auth ---
SERVICE_ACCOUNT_FILE = os.getenv("GOOGLE_SERVICE_ACCOUNT_FILE", os.path.join(os.path.dirname(__file__), "..", "service_account.json"))
SHEET_NAME = "Machine Learning Model_IchemE Cube"

# âœ… Use full scopes and open by URL instead of by name
scopes = [
    "https://www.googleapis.com/auth/spreadsheets",
    "https://www.googleapis.com/auth/drive"
]
creds = Credentials.from_service_account_file(SERVICE_ACCOUNT_FILE, scopes=scopes)
gc = gspread.authorize(creds)

# Use your actual sheet URL directly (this avoids Drive listing permissions issue)
SPREADSHEET_ID = os.getenv("GOOGLE_SPREADSHEET_ID", "YOUR_SPREADSHEET_ID_HERE")
# Example: https://docs.google.com/spreadsheets/d/<SPREADSHEET_ID>
sheet_url = f"https://docs.google.com/spreadsheets/d/{SPREADSHEET_ID}"
sh = gc.open_by_url(sheet_url)


# --- Step 3: Load dataset from specific sheet ---
worksheet = sh.worksheet("Houay Pano River_Laos Water Data")
data = worksheet.get_all_values()

# Remove completely empty rows
data = [row for row in data if any(cell.strip() for cell in row)]

# Make DataFrame safely
df = pd.DataFrame(data[1:], columns=data[0])

print("ðŸ§¾ Original columns from Google Sheets:")
print(df.columns.tolist())

# --- Step 4: Clean and standardize columns ---
import re

# Lowercase + strip spaces
df.columns = df.columns.str.strip().str.lower()

# Flexible rename logic for your 8 headers
def smart_rename(col):
    if re.search(r'date', col):
        return 'Date'
    elif re.search(r't\b|\(Â°c\)', col):
        return 'T'
    elif re.search(r'ec\b|\(Âµs/cm\)', col):
        return 'EC'
    elif re.search(r'ph', col):
        return 'pH'
    elif re.search(r'turbidity', col):
        return 'Turbidity'
    elif re.search(r'e[\W_]*coli', col):
        return 'Ecoli'
    elif re.search(r'precipitation|rain', col):
        return 'Precipitation'
    elif re.search(r'uv', col):
        return 'UV'
    else:
        return None  # ignore blanks

df.columns = [smart_rename(c) for c in df.columns]
df = df.loc[:, df.columns.notna()]

expected_cols = ['Date', 'T', 'EC', 'pH', 'Turbidity', 'Ecoli', 'Precipitation', 'UV']
df = df[[c for c in expected_cols if c in df.columns]]

print(f"âœ… Columns kept: {df.columns.tolist()}")

# --- Step 5: Convert numeric columns safely ---
numeric_cols = [c for c in ['T', 'EC', 'pH', 'Turbidity', 'Ecoli', 'Precipitation', 'UV'] if c in df.columns]
print(f"ðŸ“Š Found numeric columns: {numeric_cols}")

for col in numeric_cols:
    df[col] = pd.to_numeric(df[col], errors='coerce')

# Drop invalid rows
df = df.dropna(subset=numeric_cols)

if 'Ecoli' in df.columns:
    df = df[df['Ecoli'] >= 0]
else:
    raise KeyError("âŒ 'Ecoli' column not found after cleaning!")

print(f"âœ… Clean dataset size: {df.shape[0]} samples")


# --- Step 6: Split features and target ---
from sklearn.model_selection import train_test_split

# Define features (X) and target (y)
# Use all available predictors except Ecoli (the one we want to predict)
X = df[['T', 'EC', 'pH', 'Turbidity', 'Precipitation', 'UV']]
y = df['Ecoli']

# Split into train and test sets (80/20)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("âœ… Data successfully split into training and test sets:")
print(f"   Training samples: {X_train.shape[0]}")
print(f"   Testing samples: {X_test.shape[0]}")


# --- Step 7: Split data ---
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# --- Step 8: Train Random Forest model ---
model = RandomForestRegressor(
    n_estimators=300,
    max_depth=None,
    random_state=42,
    n_jobs=-1
)
model.fit(X_train, y_train)

# --- Step 9: Evaluate performance ---
y_pred = model.predict(X_test)
mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

print("\nðŸ“Š Model Performance:")
print(f"MAE: {mae:.3f} | RMSE: {rmse:.3f} | RÂ²: {r2:.3f}")

# --- Step 10: Save and plot results ---
save_dir = os.path.join(os.path.dirname(__file__), "..", "figures"); os.makedirs(save_dir, exist_ok=True)
os.makedirs(save_dir, exist_ok=True)

# Plot 1: Actual vs Predicted
plt.figure(figsize=(6,6))
plt.scatter(y_test, y_pred, alpha=0.7, edgecolors='k')
plt.xlabel("Actual log10(E. coli)")
plt.ylabel("Predicted log10(E. coli)")
plt.title("Random Forest Prediction Accuracy")
plt.plot([y.min(), y.max()], [y.min(), y.max()], 'r--')
plt.grid(True)
plot1_path = os.path.join(save_dir, "actual_vs_predicted.png")
plt.savefig(plot1_path, dpi=200)
plt.close()

# Plot 2: Residuals
residuals = y_test - y_pred
plt.figure(figsize=(6,4))
plt.scatter(y_pred, residuals, alpha=0.6, edgecolor='k')
plt.axhline(0, color='r', linestyle='--')
plt.xlabel("Predicted log10(E. coli)")
plt.ylabel("Residuals")
plt.title("Residual Plot")
plt.grid(True)
plot2_path = os.path.join(save_dir, "residuals.png")
plt.savefig(plot2_path, dpi=200)
plt.close()

# Plot 3: Feature importance
importances = model.feature_importances_
features = X.columns
plt.figure(figsize=(6,4))
plt.barh(features, importances, color='skyblue')
plt.xlabel("Feature Importance")
plt.title("Feature Importance (Random Forest)")
plt.grid(True, axis='x', linestyle='--', alpha=0.7)
plot3_path = os.path.join(save_dir, "feature_importance.png")
plt.savefig(plot3_path, dpi=200)
plt.close()

# --- Step 11: Save model and feature importance ---
importance_df = pd.DataFrame({
    'Feature': features,
    'Importance': importances
}).sort_values(by='Importance', ascending=False)

models_dir = os.path.join(os.path.dirname(__file__), "..", "models"); os.makedirs(models_dir, exist_ok=True); model_path = os.path.join(models_dir, "ecoli_random_forest.pkl")
joblib.dump(model, model_path)

# --- Step 12: Upload "Model Performance" tab ---
try:
    perf_sheet = sh.worksheet("Model Performance")
    perf_sheet.clear()
except gspread.exceptions.WorksheetNotFound:
    perf_sheet = sh.add_worksheet(title="Model Performance", rows="10", cols="4")

perf_data = [
    ["Timestamp", "MAE", "RMSE", "RÂ²", "Samples"],
    [timestamp, mae, rmse, r2, df.shape[0]]
]
perf_sheet.update("A1", perf_data)

print("ðŸ“¤ Model performance uploaded to 'Model Performance' sheet (no visualization).")
# --- Step 13: Upload "Training Model Results" tab ---
try:
    train_sheet = sh.worksheet("Training Model Results")
    train_sheet.clear()
except gspread.exceptions.WorksheetNotFound:
    train_sheet = sh.add_worksheet(title="Training Model Results", rows="50", cols="6")

train_sheet.update("A1", [["Feature Importance"]])
train_sheet.update("A2", [importance_df.columns.tolist()])
train_sheet.update("A3", importance_df.values.tolist())

train_sheet.update("E1", [["Model Info", "Value"]])
train_sheet.update("E2", [
    ["n_estimators", 300],
    ["max_depth", "None"],
    ["Train Size", len(X_train)],
    ["Test Size", len(X_test)],
    ["Timestamp", timestamp]
])

print("ðŸ“¤ Training results uploaded to 'Training Model Results' sheet.")

# --- Step 13.1: Add Feature Importance Chart to "Training Model Results" ---
from googleapiclient.discovery import build
service = build('sheets', 'v4', credentials=creds)

# Get sheet ID for "Training Model Results"
sheet_metadata = service.spreadsheets().get(spreadsheetId=spreadsheet_id).execute()
sheets = sheet_metadata.get("sheets", "")
train_sheet_id = None
for s in sheets:
    if s["properties"]["title"] == "Training Model Results":
        train_sheet_id = s["properties"]["sheetId"]
        break

if train_sheet_id is None:
    raise ValueError("âŒ Could not find 'Training Model Results' sheet ID!")

# Define the chart request for Feature Importance
add_feature_chart_request = {
    "requests": [
        {
            "addChart": {
                "chart": {
                    "spec": {
                        "title": "Feature Importance (Random Forest)",
                        "basicChart": {
                            "chartType": "BAR",
                            "legendPosition": "BOTTOM_LEGEND",
                            "axis": [
                                {"position": "BOTTOM_AXIS", "title": "Importance"},
                                {"position": "LEFT_AXIS", "title": "Feature"}
                            ],
                            "domains": [
                                {
                                    "domain": {
                                        "sourceRange": {
                                            "sources": [
                                                {
                                                    "sheetId": train_sheet_id,
                                                    "startRowIndex": 2,   # Features start here
                                                    "endRowIndex": 2 + len(importance_df),
                                                    "startColumnIndex": 0,  # Column A: Feature
                                                    "endColumnIndex": 1
                                                }
                                            ]
                                        }
                                    }
                                }
                            ],
                            "series": [
                                {
                                    "series": {
                                        "sourceRange": {
                                            "sources": [
                                                {
                                                    "sheetId": train_sheet_id,
                                                    "startRowIndex": 2,
                                                    "endRowIndex": 2 + len(importance_df),
                                                    "startColumnIndex": 1,  # Column B: Importance
                                                    "endColumnIndex": 2
                                                }
                                            ]
                                        }
                                    },
                                    "targetAxis": "BOTTOM_AXIS"
                                }
                            ]
                        }
                    },
                    "position": {
                        "overlayPosition": {
                            "anchorCell": {
                                "sheetId": train_sheet_id,
                                "rowIndex": 2,
                                "columnIndex": 4  # Position near model info table
                            },
                            "offsetXPixels": 20,
                            "offsetYPixels": 20
                        }
                    }
                }
            }
        }
    ]
}

# Execute the request
service.spreadsheets().batchUpdate(
    spreadsheetId=SPREADSHEET_ID,
    body=add_feature_chart_request
).execute()

print("ðŸ“Š Feature importance chart added to 'Training Model Results' sheet.")



print("\nâœ… All tasks completed successfully!")
).execute()
sheets = sheet_metadata.get("sheets", "")
train_sheet_id = None
for s in sheets:
    if s["properties"]["title"] == "Training Model Results":
        train_sheet_id = s["properties"]["sheetId"]
        break

if train_sheet_id is None:
    raise ValueError("âŒ Could not find 'Training Model Results' sheet ID!")

# Define the chart request for Feature Importance
add_feature_chart_request = {
    "requests": [
        {
            "addChart": {
                "chart": {
                    "spec": {
                        "title": "Feature Importance (Random Forest)",
                        "basicChart": {
                            "chartType": "BAR",
                            "legendPosition": "BOTTOM_LEGEND",
                            "axis": [
                                {"position": "BOTTOM_AXIS", "title": "Importance"},
                                {"position": "LEFT_AXIS", "title": "Feature"}
                            ],
                            "domains": [
                                {
                                    "domain": {
                                        "sourceRange": {
                                            "sources": [
                                                {
                                                    "sheetId": train_sheet_id,
                                                    "startRowIndex": 2,   # Features start here
                                                    "endRowIndex": 2 + len(importance_df),
                                                    "startColumnIndex": 0,  # Column A: Feature
                                                    "endColumnIndex": 1
                                                }
                                            ]
                                        }
                                    }
                                }
                            ],
                            "series": [
                                {
                                    "series": {
                                        "sourceRange": {
                                            "sources": [
                                                {
                                                    "sheetId": train_sheet_id,
                                                    "startRowIndex": 2,
                                                    "endRowIndex": 2 + len(importance_df),
                                                    "startColumnIndex": 1,  # Column B: Importance
                                                    "endColumnIndex": 2
                                                }
                                            ]
                                        }
                                    },
                                    "targetAxis": "BOTTOM_AXIS"
                                }
                            ]
                        }
                    },
                    "position": {
                        "overlayPosition": {
                            "anchorCell": {
                                "sheetId": train_sheet_id,
                                "rowIndex": 2,
                                "columnIndex": 4  # Position near model info table
                            },
                            "offsetXPixels": 20,
                            "offsetYPixels": 20
                        }
                    }
                }
            }
        }
    ]
}

# Execute the request
service.spreadsheets().batchUpdate(
    spreadsheetId=SPREADSHEET_ID,
    body=add_feature_chart_request
).execute()

print("ðŸ“Š Feature importance chart added to 'Training Model Results' sheet.")



print("\nâœ… All tasks completed successfully!")