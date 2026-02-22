#!/usr/bin/env python3
"""
predict.py - Production-ready prediction model for BRRR analysis.
"""
import json
import os
import sys
import pandas as pd
import numpy as np

import sys
import os
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import config

def predict_arv(row):
    """Predict ARV based on ZHVI and price data"""
    zhvi = row.get('zhvi_used', 0)
    if pd.isna(zhvi) or zhvi <= 0: return None
    price = row.get('price', 0)
    if pd.notna(price) and price > 0:
        price_zhvi_ratio = price / zhvi
        return zhvi * 0.95 if price_zhvi_ratio < 0.5 else price * 1.15
    return zhvi * 0.9

def predict_rent(row, rent_sqft_map):
    """Predict monthly rent based on sqft and city rates"""
    sqft = row.get('sqft', 1500)
    if pd.isna(sqft) or sqft <= 0: sqft = 1500
    city = row.get('city', 'UNKNOWN')
    rate = rent_sqft_map.get(city, 0.6)
    return sqft * rate

def run(force=False):
    """
    Generates predictions using pre-computed target values from feature engineering.
    """
    if not force and os.path.exists(config.PREDICTIONS_JSONL):
        print(f"  -> {config.PREDICTIONS_JSONL.name} exists, skipping prediction.")
        return

    print("  -> Running prediction...")
    
    df = pd.read_csv(config.FEATURES_CSV)

    results = []
    for _, row in df.iterrows():
        price = row.get('price')
        # Use pre-computed target values from feature engineering
        pred_arv = row.get('target_arv')  # Already computed from ZHVI * 0.90
        pred_rent = row.get('target_rent')  # Already computed from rent_used or ZHVI
        
        # Calculate yield if we have both
        if pd.notna(pred_rent) and pd.notna(price) and price > 0:
            pred_yield = (pred_rent * 12 / price) * 100
        else:
            pred_yield = None
        
        out = {
            "property_id": row.get('property_id'),
            "address": row.get('address'),
            "city": row.get('city'),
            "price": float(price) if pd.notna(price) else None,
            "predicted_arv": float(pred_arv) if pd.notna(pred_arv) else None,
            "predicted_rent": float(pred_rent) if pd.notna(pred_rent) else None,
            "predicted_yield_pct": float(pred_yield) if pd.notna(pred_yield) else None,
        }
        results.append(out)

    # Save results
    with open(config.PREDICTIONS_JSONL, "w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")
            
    summary_df = pd.DataFrame(results)
    summary_df.to_json(config.PREDICTIONS_APP_JSON, orient='records', indent=2)

    print(f"  -> Saved {len(results)} predictions to {config.PREDICTIONS_JSONL.name}")

if __name__ == "__main__":
    run(force=True)
