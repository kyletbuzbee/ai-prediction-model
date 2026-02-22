"""
config.py - Central configuration for the BRRR project.
"""
from pathlib import Path

# Project root directory
ROOT_DIR = Path(__file__).parent.parent

# Data directories
DATA_DIR = ROOT_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
EXTERNAL_DATA_DIR = DATA_DIR / "external"

# Legacy data folder (contains Zillow, HPI, FMR data)
LEGACY_DATA_DIR = ROOT_DIR / "data_folder"

# Other directories
MODELS_DIR = ROOT_DIR / "models"
REPORTS_DIR = ROOT_DIR / "reports"
SRC_DIR = ROOT_DIR / "src"

# Raw data files
PROPERTY_FILES = [
    RAW_DATA_DIR / "BRRR Properties - Sheet1.csv",
    RAW_DATA_DIR / "BRRR Properties - Sheet5.csv",
    RAW_DATA_DIR / "BRRR Properties - Sheet6.csv",
    RAW_DATA_DIR / "BRRR Properties - TOP.csv",
]

# Processed data files
COMBINED_PROPERTIES_CSV = PROCESSED_DATA_DIR / "properties.csv"
ENRICHED_PROPERTIES_CSV = PROCESSED_DATA_DIR / "properties_enriched.csv"
FEATURES_CSV = PROCESSED_DATA_DIR / "features_east_tx_v2.csv"

# Prediction output
PREDICTIONS_JSONL = REPORTS_DIR / "predictions_final.jsonl"
PREDICTIONS_APP_JSON = REPORTS_DIR / "predictions_for_app.json"
