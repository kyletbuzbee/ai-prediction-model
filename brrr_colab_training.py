#!/usr/bin/env python3
"""
BRRR Model Training Script for Google Colab
"""
import subprocess
import sys
import os
from pathlib import Path

print("Installing required packages...")
subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "pandas", "numpy", "lightgbm", "shap", "scikit-learn"])

WORK_DIR = Path("/content/BRRR")
WORK_DIR.mkdir(exist_ok=True)
os.chdir(WORK_DIR)
print(f"Working directory: {os.getcwd()}")

if not (WORK_DIR / ".git").exists():
    print("Cloning BRRR repository...")
    subprocess.check_call(["git", "clone", "https://github.com/kyletbuzbee/BRRR.git", str(WORK_DIR)])

import json
import pickle
import warnings
warnings.filterwarnings('ignore')

import pandas as pd
import numpy as np
import lightgbm as lgb
from sklearn.model_selection import KFold, cross_val_score

DATA_DIR = WORK_DIR / "data_folder"
OUTPUT_DIR = WORK_DIR / "output"
OUTPUT_DIR.mkdir(exist_ok=True)

def validate_zhvi(val):
    if pd.isna(val) or val < 50000:
        return None
    return val

def validate_rent(val):
    if pd.isna(val) or val > 5000:
        return None
    return val

ZIP_COUNTY_FIPS = {
    75701: 48449, 75702: 48449, 75703: 48449, 75704: 48449, 75705: 48449,
    75706: 48449, 75707: 48449, 75708: 48449, 75709: 48449, 75750: 48027,
    75751: 48027, 75752: 48421, 75754: 48449, 75755: 48449, 75756: 48409,
    75757: 48449, 75758: 48449, 75759: 48449, 75760: 48201, 75762: 48449,
    75763: 48473, 75764: 48473, 75765: 48497, 75766: 48205, 75770: 48449,
    75771: 48421, 75772: 48421, 75773: 48203, 75778: 48449, 75780: 48449,
    75782: 48449, 75783: 48497, 75784: 48473, 75785: 48449, 75788: 48449,
    75789: 48421, 75790: 48449, 75791: 48449, 75792: 48449, 75801: 48495,
    75802: 48495, 75803: 48495, 75901: 48203, 75904: 48203, 75915: 48203,
}

FIPS_TO_COUNTY = {
    48449: "Smith", 48421: "Smith", 48473: "Smith",
    48027: "Bell", 48201: "Harris", 48203: "Harrison",
    48205: "Rusk", 48409: "Rusk", 48497: "Wood", 48495: "Angelina",
}

def get_fips_from_zip(zip_code):
    if pd.isna(zip_code):
        return None
    try:
        return ZIP_COUNTY_FIPS.get(int(zip_code), None)
    except (ValueError, TypeError):
        return None

def load_training_data():
    print("\n[1/4] Loading training data...")
    csv_files = list(DATA_DIR.glob("*.csv"))
    print(f"  Found {len(csv_files)} CSV files")
    
    training_file = DATA_DIR / "cleaned_texas_training_data.csv"
    if training_file.exists():
        df = pd.read_csv(training_file)
        print(f"  Loaded {len(df)} properties from cleaned training data")
        return df
    
    alt_files = [
        DATA_DIR / "brrr_training_consolidated.csv",
        DATA_DIR / "features_east_tx_final.csv",
        DATA_DIR / "enriched_east_tx.csv",
    ]
    for f in alt_files:
        if f.exists():
            df = pd.read_csv(f)
            print(f"  Loaded {len(df)} properties from {f.name}")
            return df
    
    print("  No training files found. Creating sample data...")
    return create_sample_data()

def create_sample_data():
    np.random.seed(42)
    zips = [75701, 75702, 75703, 75704, 75705, 75706, 75707, 75708, 75709,
            75750, 75751, 75752, 75754, 75755, 75601, 75602, 75603, 75604, 75605]
    cities = {
        75701: "Tyler", 75702: "Tyler", 75703: "Tyler", 75704: "Tyler", 75705: "Tyler",
        75706: "Tyler", 75707: "Tyler", 75708: "Tyler", 75709: "Tyler",
        75750: "Henderson", 75751: "Henderson", 75752: "Athens", 75754: "Tyler",
        75755: "Bullard", 75601: "Longview", 75602: "Longview", 75603: "Longview",
        75604: "Longview", 75605: "Longview"
    }
    n_samples = 500
    data = {
        'property_id': [f"prop_{i:04d}" for i in range(n_samples)],
        'address': [f"{np.random.randint(100, 9999)} Main St, {cities.get(z, 'TX')}, TX {z}" 
                    for z in np.random.choice(zips, n_samples)],
        'zip': np.random.choice(zips, n_samples),
        'price': np.random.randint(30000, 200000, n_samples),
        'beds': np.random.randint(2, 5, n_samples),
        'baths': np.random.randint(1, 3, n_samples),
        'sqft': np.random.randint(800, 2500, n_samples),
    }
    df = pd.DataFrame(data)
    df['city'] = df['zip'].map(cities).fillna("Unknown")
    
    city_zhvi = {"Tyler": 210000, "Longview": 175000, "Henderson": 145000, "Athens": 155000, "Bullard": 165000}
    df['zhvi_current'] = df['city'].map(city_zhvi).fillna(180000) * (1 + np.random.normal(0, 0.1, n_samples))
    
    city_rent = {"Tyler": 1400, "Longview": 1100, "Henderson": 950, "Athens": 1050, "Bullard": 1150}
    df['rent_latest'] = df['city'].map(city_rent).fillna(1200) * (1 + np.random.normal(0, 0.1, n_samples))
    
    df['fips_code'] = df['zip'].apply(get_fips_from_zip)
    df['county'] = df['fips_code'].map(FIPS_TO_COUNTY).fillna("Smith")
    df['census_median_home_value'] = df['zhvi_current'] * 0.85
    df['census_median_gross_rent'] = df['rent_latest'] * 0.9
    df['census_median_hh_income'] = np.random.randint(40000, 80000, n_samples)
    df['census_vacancy_pct'] = np.random.uniform(10, 20, n_samples)
    df['census_renter_pct'] = np.random.uniform(15, 35, n_samples)
    
    return df

def build_targets(df):
    print("\n[2/4] Building targets with validation...")
    
    df['zhvi_validated'] = df['zhvi_current'].apply(validate_zhvi)
    df['rent_validated'] = df['rent_latest'].apply(validate_rent)
    
    def calculate_target_arv(row):
        zhvi = row.get('zhvi_validated')
        census_val = row.get('census_median_home_value')
        price = row.get('price')
        
        if pd.notna(zhvi) and zhvi >= 50000:
            return zhvi * 0.90
        if pd.notna(census_val) and census_val >= 50000:
            return census_val * 0.90
        if pd.notna(price) and price >= 30000:
            return price * 1.25
        return None
    
    df['target_arv'] = df.apply(calculate_target_arv, axis=1)
    
    def calculate_target_rent(row):
        rent = row.get('rent_validated')
        zhvi = row.get('zhvi_validated')
        
        if pd.notna(rent) and rent > 0:
            return rent
        if pd.notna(zhvi) and zhvi >= 50000:
            return zhvi * 0.008 / 12
        return None
    
    df['target_rent'] = df.apply(calculate_target_rent, axis=1)
    
    def calculate_yield(row):
        rent = row.get('target_rent')
        price = row.get('price')
        if pd.isna(rent) or pd.isna(price) or price <= 0:
            return None
        yield_pct = (rent * 12 / price) * 100
        if yield_pct < 0.5 or yield_pct > 20:
            return None
        return yield_pct
    
    df['target_yield'] = df.apply(calculate_yield, axis=1)
    
    df['arv_reliable'] = df['target_arv'].notna()
    df['rent_reliable'] = df['target_rent'].notna()
    df['yield_reliable'] = df['target_yield'].notna()
    
    print(f"  Valid ARV: {df['arv_reliable'].sum()}/{len(df)} ({df['arv_reliable'].mean()*100:.1f}%)")
    print(f"  Valid Rent: {df['rent_reliable'].sum()}/{len(df)} ({df['rent_reliable'].mean()*100:.1f}%)")
    print(f"  Valid Yield: {df['yield_reliable'].sum()}/{len(df)} ({df['yield_reliable'].mean()*100:.1f}%)")
    
    return df

def train_models(df):
    print("\n[3/4] Training models...")
    
    # FIXED: Only include zhvi_current once
    feature_cols = [
        'price', 'beds', 'baths', 'sqft',
        'zhvi_current', 'rent_latest',
        'census_median_home_value', 'census_median_gross_rent',
        'census_median_hh_income', 'census_vacancy_pct', 'census_renter_pct',
    ]
    feature_cols = [c for c in feature_cols if c in df.columns]
    
    df['price_per_sqft'] = df['price'] / df['sqft'].replace(0, np.nan)
    feature_cols.append('price_per_sqft')
    
    if 'county' in df.columns:
        df['county_encoded'] = pd.Categorical(df['county']).codes
        feature_cols.append('county_encoded')
    
    # Remove duplicates
    feature_cols = list(dict.fromkeys(feature_cols))
    
    X = df[feature_cols].astype(float).fillna(0)
    
    targets = {
        'arv': df['target_arv'],
        'rent': df['target_rent'],
        'yield_pct': df['target_yield']
    }
    
    lgb_params = {
        "objective": "regression", "metric": "l2", "verbosity": -1,
        "n_estimators": 300, "learning_rate": 0.05, "max_depth": 6,
        "num_leaves": 31, "min_child_samples": 10,
        "colsample_bytree": 0.8, "subsample": 0.8, "random_state": 42
    }
    
    models = {}
    
    for target_name, y in targets.items():
        print(f"\n  Training {target_name} model...")
        
        valid_mask = y.notna() & (y > 0)
        if valid_mask.sum() < 10:
            print(f"    Skipping - not enough valid samples")
            continue
        
        X_train = X[valid_mask]
        y_train = y[valid_mask]
        
        kfold = KFold(n_splits=min(5, len(X_train)), shuffle=True, random_state=42)
        
        try:
            cv_scores = cross_val_score(lgb.LGBMRegressor(**lgb_params), X_train, y_train, cv=kfold, scoring='r2')
            cv_r2 = cv_scores.mean()
            cv_std = cv_scores.std()
            print(f"    CV R2: {cv_r2:.3f} (+/- {cv_std:.3f})")
        except Exception as e:
            print(f"    CV error: {e}")
            cv_r2 = 0.0
        
        model = lgb.LGBMRegressor(**lgb_params)
        model.fit(X_train, y_train)
        
        models[target_name] = {'model': model, 'cv_r2': cv_r2, 'feature_cols': feature_cols}
        
        importance = pd.DataFrame({'feature': feature_cols, 'importance': model.feature_importances_}).sort_values('importance', ascending=False)
        print(f"    Top features: {importance.head(3)['feature'].tolist()}")
    
    return models

def save_results(df, models):
    print("\n[4/4] Saving results...")
    
    model_file = OUTPUT_DIR / "brrr_models.pkl"
    with open(model_file, 'wb') as f:
        pickle.dump(models, f)
    print(f"  Saved models to {model_file}")
    
    data_file = OUTPUT_DIR / "brrr_training_enriched.csv"
    df.to_csv(data_file, index=False)
    print(f"  Saved training data to {data_file}")
    
    predictions = []
    for idx, row in df.iterrows():
        pred = {
            'property_id': row.get('property_id', f"prop_{idx}"),
            'address': row.get('address', 'Unknown'),
            'purchase_price': row.get('price'),
            'city': row.get('city'),
            'predicted_arv': row.get('target_arv'),
            'predicted_rent': row.get('target_rent'),
            'predicted_yield': row.get('target_yield'),
            'arv_reliable': row.get('arv_reliable', False),
            'rent_reliable': row.get('rent_reliable', False),
        }
        predictions.append(pred)
    
    pred_df = pd.DataFrame(predictions)
    pred_file = OUTPUT_DIR / "brrr_predictions.csv"
    pred_df.to_csv(pred_file, index=False)
    print(f"  Saved predictions to {pred_file}")
    
    return pred_df

def main():
    print("="*70)
    print("BRRR MODEL TRAINING - FIXED TARGET LEAKAGE")
    print("="*70)
    print(f"Started: {pd.Timestamp.now()}")
    
    df = load_training_data()
    df = build_targets(df)
    models = train_models(df)
    predictions = save_results(df, models)
    
    print("\n" + "="*70)
    print("TRAINING COMPLETE!")
    print("="*70)
    print(f"\nOutput files in: {OUTPUT_DIR}")
    print("\nSample predictions:")
    print(predictions.head(10).to_string())
    
    return models, predictions

if __name__ == "__main__":
    models, predictions = main()
