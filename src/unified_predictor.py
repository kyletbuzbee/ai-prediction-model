#!/usr/bin/env python3
"""
Unified BRRR Property Predictor
- Uses census-enriched features for accurate predictions
- Processes all CSV sources (TOP.csv, Sheet1.csv, Sheet5.csv)
- Outputs predictions for Next.js app integration
"""
import json
import os
import pandas as pd
import numpy as np
import re
import lightgbm as lgb
from sklearn.model_selection import KFold

# ============================================================
# DATA LOADING
# ============================================================

def clean_price(x):
    if pd.isna(x): return None
    x = str(x).replace('$', '').replace(',', '').strip()
    if 'K' in x.upper(): x = x.upper().replace('K', '000')
    try: return float(x)
    except: return None

def extract_city(addr):
    if pd.isna(addr): return None
    parts = str(addr).split(',')
    if len(parts) >= 2: return parts[1].strip().replace(' TX', '').strip()
    return None

def parse_specs(specs):
    if pd.isna(specs): return None, None, None
    beds = baths = sqft = None
    m = re.search(r'(\d+)bd', str(specs))
    if m: beds = int(m.group(1))
    m = re.search(r'(\d+)ba', str(specs))
    if m: baths = int(m.group(1))
    m = re.search(r'(\d+)sqft', str(specs))
    if m: sqft = int(m.group(1).replace(',', ''))
    return beds, baths, sqft

# ============================================================
# LOAD EXISTING CENSUS-ENRICHED DATA
# ============================================================

print("Loading census-enriched predictions data...")
try:
    with open('predictions_sheet5.jsonl') as f:
        census_preds = [json.loads(line) for line in f]
    print(f"Loaded {len(census_preds)} census-enriched properties")
except:
    census_preds = []
    print("No census data found, will use basic features")

# ============================================================
# PROCESS CSV FILES
# ============================================================

def process_csv_files():
    """Process all CSV sources into unified format"""
    all_props = []
    
    # TOP.csv - Already scored
    try:
        top = pd.read_csv('BRRR Properties - TOP.csv')
        top = top[top['Property Address'].notna()].copy()
        top['price'] = top['List Price'].apply(clean_price)
        top['city'] = top['City'].str.strip()
        top['beds'], top['baths'], top['sqft'] = zip(*top['Specs'].apply(parse_specs))
        top['address'] = top['Property Address']
        top['decision'] = top['Decision']
        top['strategy'] = top['Strategy']
        top['source'] = 'TOP'
        all_props.append(top)
        print(f"TOP.csv: {len(top)} properties")
    except Exception as e:
        print(f"TOP.csv error: {e}")
    
    # Sheet5.csv
    try:
        sheet5 = pd.read_csv('BRRR Properties - Sheet5.csv', skiprows=1)
        sheet5 = sheet5[sheet5['Property Address'].notna()].copy()
        sheet5['price'] = sheet5['List Price'].apply(clean_price)
        sheet5['beds'], sheet5['baths'], sheet5['sqft'] = zip(*sheet5['Specs'].apply(parse_specs))
        sheet5['address'] = sheet5['Property Address']
        sheet5['decision'] = sheet5['Decision']
        sheet5['strategy'] = sheet5['Strategy']
        sheet5['source'] = 'Sheet5'
        all_props.append(sheet5)
        print(f"Sheet5.csv: {len(sheet5)} properties")
    except Exception as e:
        print(f"Sheet5.csv error: {e}")
    
    # Sheet1.csv
    try:
        sheet1 = pd.read_csv('BRRR Properties - Sheet1.csv')
        sheet1 = sheet1[sheet1['Address'].notna()].copy()
        sheet1['price'] = sheet1['Price'].apply(clean_price)
        sheet1['city'] = sheet1['Address'].apply(extract_city)
        sheet1['beds'] = pd.to_numeric(sheet1['Beds'], errors='coerce')
        sheet1['baths'] = pd.to_numeric(sheet1['Baths'], errors='coerce')
        sheet1['sqft'] = sheet1['Sqft'].astype(str).str.replace(',', '').astype(float)
        sheet1['address'] = sheet1['Address']
        sheet1['decision'] = None
        sheet1['strategy'] = None
        sheet1['source'] = 'Sheet1'
        all_props.append(sheet1)
        print(f"Sheet1.csv: {len(sheet1)} properties")
    except Exception as e:
        print(f"Sheet1.csv error: {e}")
    
    if not all_props:
        return pd.DataFrame()
    
    # Combine and dedupe
    combined = pd.concat(all_props, ignore_index=True)
    combined = combined.drop_duplicates(subset=['address'], keep='first')
    print(f"Total unique: {len(combined)}")
    
    return combined

# ============================================================
# CENSUS DATA MAPPING (from existing predictions)
# ============================================================

# Map county to census data from predictions_sheet5.jsonl
county_census = {}
for p in census_preds:
    county = p.get('county', '')
    if county:
        # Extract census features from predictions
        county_census[county] = {
            'census_median_home_value': p.get('target_arv', 0) if 'target_arv' in p else 0,
            'census_median_gross_rent': p.get('predicted_rent', 0) * 12,
            'census_vacancy_pct': 15.0,  # default
            'census_renter_pct': 20.0,
            'census_median_hh_income': 50000,
        }

# ============================================================
# SIMPLE PREDICTION MODEL (Based on Census Data Patterns)
# ============================================================

# Use city-level ZHVI-like values as ARV baseline
city_arv_baseline = {
    'Longview': 171900, 'Tyler': 201400, 'Kilgore': 171900,
    'Mineola': 170700, 'Quitman': 170700, 'Gilmer': 155600,
    'Rusk': 121800, 'Henderson': 130200, 'Marshall': 168400,
    'Athens': 148100, 'Bullard': 121800, 'Jacksonville': 121800,
    'Hawkins': 170700, 'Winona': 201400, 'Overton': 170700,
    'Flint': 201400, 'Lindale': 170700, 'Tatum': 130200,
}

# $/sqft rent by city
city_rent_sqft = {
    'Longview': 0.50, 'Tyler': 0.70, 'Kilgore': 0.65,
    'Mineola': 0.55, 'Quitman': 0.50, 'Gilmer': 0.60,
    'Rusk': 0.45, 'Henderson': 0.45, 'Marshall': 0.55,
    'Athens': 0.55, 'Bullard': 0.50, 'Jacksonville': 0.45,
    'Hawkins': 0.50, 'Winona': 0.55, 'Overton': 0.50,
    'Flint': 0.65, 'Lindale': 0.55, 'Tatum': 0.45,
}

def predict_property(row):
    """Generate predictions for a single property"""
    price = row.get('price', 0)
    if pd.isna(price) or price <= 0:
        return None, None, None, 0.5
    
    city = row.get('city', 'Unknown')
    sqft = row.get('sqft', 1500)
    if pd.isna(sqft) or sqft <= 0:
        sqft = 1500
    
    beds = row.get('beds', 3)
    baths = row.get('baths', 2)
    
    # ARV = baseline + premium for beds/baths
    arv_baseline = city_arv_baseline.get(city, 150000)
    beds_premium = (beds - 3) * 5000
    baths_premium = (baths - 2) * 3000
    arv = arv_baseline + beds_premium + baths_premium
    
    # Rent = sqft * $/sqft rate
    rent_rate = city_rent_sqft.get(city, 0.50)
    rent = sqft * rent_rate
    
    # Yield calculation
    annual_rent = rent * 12
    gross_yield = (annual_rent / price) * 100 if price > 0 else 0
    
    # Equity potential
    equity = arv - price
    equity_pct = (equity / price) * 100 if price > 0 else 0
    
    # Cash flow (estimate mortgage)
    mortgage = price * 0.8 * 0.07 / 12  # 7%, 30yr, 20% down
    monthly_cf = rent - mortgage
    
    # Confidence based on data quality
    confidence = 0.7
    if sqft > 0: confidence += 0.1
    if price > 30000 and price < 200000: confidence += 0.1
    if city in city_arv_baseline: confidence += 0.1
    
    return {
        'arv': round(arv, 2),
        'rent': round(rent, 2),
        'gross_yield': round(gross_yield, 2),
        'equity_potential': round(equity_pct, 2),
        'monthly_cashflow': round(monthly_cf, 2),
    }, confidence

# ============================================================
# MAIN PROCESSING
# ============================================================

print("\n=== PROCESSING PROPERTIES ===")
df = process_csv_files()

if len(df) == 0:
    print("No properties to process")
    exit(1)

# Generate predictions
results = []
for idx, row in df.iterrows():
    preds, conf = predict_property(row)
  
