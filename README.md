# Industrial Machine Predictive Maintenance

An enterprise-style Streamlit web application for real-time and batch industrial machine failure prediction and condition monitoring, powered by a trained scikit-learn Random Forest pipeline.

## Overview

- **Landing Page**: Full-screen industrial machining background video (`static/industrial_factory.webm`) with a clean dark-navy overlay, platform overview, and direct dashboard entry.
- **Dashboard & Monitoring**: Live session KPIs (total machines analyzed, normal machines, failure-risk machines, average predicted failure probability), failure risk trend chart, telemetry overview, and activity log.
- **Single Machine Prediction**: Interactive 6-feature engineering form with validation, derived thermal delta ($\Delta T$) and shaft power indicators, probability vs. threshold visualization, and inspection recommendations.
- **Batch CSV Analysis**: Upload a CSV of machine telemetry records, validate required columns and values, inspect fleet health charts, and download the scored prediction CSV.
- **Dark / Light Theme Switcher**: Toggle between Light Mode and Dark Mode in the sidebar with adaptive Altair charts.
- **How to Use & About Model**: Built-in operator guide, dataset reference ranges, product type explanations, and model metadata.

## Dataset & Input Features

The model was trained on the **AI4I 2020 Predictive Maintenance Dataset** using six input features (identifier and failure-mode columns are excluded):

| Feature | Unit | Dataset Range | Description |
| :--- | :--- | :--- | :--- |
| `Type` | Category (`L`, `M`, `H`) | `L`, `M`, `H` | Product quality variant (Low, Medium, High) |
| `Air temperature [K]` | Kelvin (`K`) | `295.3 – 304.5` | Ambient air temperature |
| `Process temperature [K]` | Kelvin (`K`) | `305.7 – 313.8` | Internal machining process temperature |
| `Rotational speed [rpm]` | `RPM` | `1168 – 2886` | Spindle rotational speed |
| `Torque [Nm]` | `Nm` | `3.8 – 76.6` | Applied shaft torque |
| `Tool wear [min]` | `minutes` | `0 – 253` | Cumulative cutting tool wear |

> **Note:** The ranges above reflect the AI4I 2020 dataset distribution, **not** guaranteed safe operating limits or engineering safety limits.

## Model & Decision Threshold

- **Pipeline** (`machine_failure_model.joblib`):
  - `ColumnTransformer`: `OneHotEncoder(handle_unknown="ignore")` for `Type` and `passthrough` for the five numeric features.
  - `RandomForestClassifier` (serialized with `scikit-learn==1.6.1`).
- **Decision Threshold**: Preserved at **`0.40` (`40%`)**.
  - Predicted probability $\ge 0.40$ $\rightarrow$ **Failure Risk** (`1`)
  - Predicted probability $< 0.40$ $\rightarrow$ **Normal** (`0`)
- **Limitations**: Predictions are statistical estimates based on historical dataset patterns and should support—not replace—physical inspection and domain engineering judgment.

## Local Installation & Execution

```bash
# 1. Create and activate a virtual environment (Python 3.11–3.13 recommended)
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the Streamlit application
streamlit run app.py
```

## Project Structure

```text
.
├── .gitignore
├── .streamlit/
│   └── config.toml
├── static/
│   └── industrial_factory.webm
├── app.py
├── machine_failure_model.joblib
├── README.md
└── requirements.txt
```
