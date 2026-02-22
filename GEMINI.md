# Gemini Workspace Configuration: BRRR Real Estate Investment Model

## 1. Project Overview & Goal

This project is a real estate investment analysis tool designed to identify undervalued properties using the BRRR (Buy, Rehab, Rent, Refinance) strategy. It ingests property listings, enriches them with public data (Zillow, HPI, HUD FMR), and runs them through a prediction pipeline to estimate After-Repair Value (ARV), potential rent, and overall deal quality.

The primary goal is to evolve this project from a collection of disparate scripts into a structured, maintainable, and scalable machine learning system suitable for deployment and robust experimentation in environments like Kaggle or Google Colab.

---

## 2. Recommended Directory Structure

The current flat structure with numerous scripts in the root is difficult to manage. We will adopt a standard Python project structure. I will create these directories and move the files as we work on the project.

```
D:\Properties4Creation\BRRR\
├── data\                 # ALL data files (raw, interim, processed)
│   ├── raw\              # Original, untouched input CSVs and downloads
│   │   ├── BRRR Properties - Sheet1.csv
│   │   └── ... (all other initial data files)
│   ├── processed\        # Output of data processing steps
│   │   └── properties_enriched.csv
│   └── external\         # External data dumps (Zillow, HPI, etc.)
│       └── zillow\
│       └── fmr\
│
├── notebooks\            # Jupyter notebooks for exploration and analysis
│   └── 1.0-data-exploration.ipynb
│
├── reports\              # Generated analysis, figures, and summaries
│   └── prediction_summary.txt
│
├── src\                  # ALL Python source code
│   ├── __init__.py
│   ├── config.py         # Central configuration (file paths, model params)
│   │
│   ├── data_processing\  # Scripts for data ingestion and cleaning
│   │   ├── __init__.py
│   │   ├── combine_sources.py
│   │   └── feature_engineering.py
│   │
│   ├── enrichment\       # Modules for enriching data from external sources
│   │   ├── __init__.py
│   │   ├── zillow.py
│   │   ├── hpi.py
│   │   └── cad_scraper.py
│   │
│   ├── modeling\         # Model training and prediction logic
│   │   ├── __init__.py
│   │   ├── train.py
│   │   └── predict.py
│   │
│   └── pipeline.py       # Main orchestrator to run the end-to-end process
│
├── tests\                # Unit and integration tests
│   ├── __init__.py
│   ├── test_data_processing.py
│   └── test_enrichment.py
│
├── .gitignore
├── GEMINI.md             # This file
├── README.md             # High-level project documentation
└── requirements.txt      # Project dependencies
```

---

## 3. Key Scripts & Refactoring Plan

This section maps the existing scripts to their new locations and purposes within the `src` directory.

| Original Script (`/`)              | New Location (`src/`)                     | Purpose & Refactoring Notes                                                              |
| ---------------------------------- | ----------------------------------------- | ---------------------------------------------------------------------------------------- |
| `run_pipeline.py`                  | `src/pipeline.py`                         | **High Priority.** The main entry point. Will be refactored to call functions from other modules, not shell commands. |
| `train_model.py`                   | `src/modeling/train.py`                   | **High Priority.** Contains the core model training logic. Will be parameterized via `config.py`. |
| `predict_production.py` / `predict_enhanced.py` | `src/modeling/predict.py`     | **High Priority.** Unify the heuristic and ML prediction logic into a single, configurable script. |
| `combine_data.py`                  | `src/data_processing/combine_sources.py`  | Logic for merging the initial `BRRR Properties - Sheet*.csv` files.                  |
| `simple_v2.py`, `clean_kaggle_data.py` | `src/data_processing/feature_engineering.py` | Consolidate all feature creation logic here (e.g., `price_per_sqft`, ZHVI ratios). |
| `hpi_integration.py`               | `src/enrichment/hpi.py`                   | Module for all FHFA House Price Index data integration.                                  |
| `zillow_integration.py`            | `src/enrichment/zillow.py`                | Module for Zillow data (ZHVI, ZORI) integration.                                         |
| `east_texas_cad_scraper.py`        | `src/enrichment/cad_scraper.py`           | Scraper for County Appraisal District data.                                              |
| `rehab_estimator.py`               | `src/enrichment/rehab.py`                 | The logic for estimating rehab costs based on listing descriptions.                      |
| `your_deal_criteria.json`          | `src/config.py`                           | Convert this JSON to a Python dictionary within the config file for easy access.         |
| `brrr_model.pkl`                   | `models/` (New root directory)            | Trained model artifacts should be saved outside the `src` directory.                     |

---

## 4. Development & Execution Workflow

**Goal:** Simplify execution to a single, intuitive command.

1.  **Configuration:** All file paths, model parameters, and deal criteria will be centralized in `src/config.py`. This eliminates hardcoded paths in scripts.
2.  **Data Pipeline:** Running `python src/pipeline.py --step data` will execute all necessary data processing and feature engineering, reading from `data/raw` and writing to `data/processed`.
3.  **Training:** Running `python src/pipeline.py --step train` will load the processed data, train the model using `src/modeling/train.py`, and save the artifact to the `models/` directory.
4.  **Prediction:** Running `python src/pipeline.py --step predict` will load new data and the trained model to generate predictions, saving the output to the `reports/` directory.
5.  **Full Run:** Running `python src/pipeline.py` will execute the entire pipeline end-to-end.

This structured approach ensures the project is portable and easy to run in any environment, including Kaggle and Colab, by simply uploading the `src` directory and the `data`.
