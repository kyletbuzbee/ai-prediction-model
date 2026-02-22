#!/usr/bin/env python3
"""
feature_engineering.py - Enhanced feature builder
"""
import pandas as pd
import re
import os
import sys
import numpy as np

import sys
import os
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import config

def load_zillow_data(data_dir):
    """Load all Zillow data files into memory."""
    data = {}
    zillow_files = {
        'zhvi_zip': data_dir / "Zip_zhvi_uc_sfrcondo_tier_0.33_0.67_sm_sa_month.csv",
        'zhvi_bdr3': data_dir / "Zip_zhvi_bdrmcnt_3_uc_sfrcondo_tier_0.33_0.67_sm_sa_month.csv",
        'zhvi_bdr4': data_dir / "Zip_zhvi_bdrmcnt_4_uc_sfrcondo_tier_0.33_0.67_sm_sa_month.csv",
        'zori_zip': data_dir / "Zip_zori_uc_sfrcondomfr_sm_sa_month.csv",
        'growth_zip': data_dir / "Zip_zhvf_growth_uc_sfrcondo_tier_0.33_0.67_sm_sa_month.csv",
    }
    
    for key, path in zillow_files.items():
        if os.path.exists(path):
            df = pd.read_csv(path, dtype=str)
            df['RegionName'] = df['RegionName'].astype(str).str.zfill(5)
            date_cols = [c for c in df.columns if re.match(r'\d{4}-\d{2}-\d{2}', str(c))]
            if date_cols:
                latest_col = date_cols[-1]
                col_name = 'zhvi_latest' if 'zhvi' in key else 'zori_latest' if 'zori' in key else 'growth_pct'
                if 'bdr' in key: col_name = key.replace('zhvi_','')
                df[col_name] = pd.to_numeric(df[latest_col], errors='coerce')
                data[key] = df
    return data

def run(force=False):
    """
    Combines enriched property data with Zillow market data to create a 
    feature set for modeling.
    """
    if not force and os.path.exists(config.FEATURES_CSV):
        print(f"  -> {config.FEATURES_CSV.name} exists, skipping feature engineering.")
        return

    print("  -> Running feature engineering...")
    
    props = pd.read_csv(config.ENRICHED_PROPERTIES_CSV, dtype=str)
    props['price'] = pd.to_numeric(props.get('price', None), errors='coerce')
    props['sqft'] = pd.to_numeric(props.get('sqft', None), errors='coerce')
    props['beds'] = pd.to_numeric(props.get('beds', None), errors='coerce')
    props['baths'] = pd.to_numeric(props.get('baths', None), errors='coerce')
    
    # Convert zip to string with zero-padding for merge
    # Handle both float and string formats
    props['zip_str'] = props['zip'].astype(str).str.replace('.0', '', regex=False).str.strip()
    props['zip_str'] = props['zip_str'].replace('nan', '').str.zfill(5)

    zillow_data = load_zillow_data(config.LEGACY_DATA_DIR)

    df = props.copy()

    # Merge Zillow data - only select needed columns to avoid duplicates
    # Use zip_str for matching with zero-padded ZIP codes
    if 'zhvi_zip' in zillow_data:
        zhvi_df = zillow_data['zhvi_zip'][['RegionName', 'zhvi_latest']].copy()
        df = df.merge(zhvi_df, left_on='zip_str', right_on='RegionName', how='left', suffixes=('', '_zhvi'))

    if 'zhvi_bdr3' in zillow_data:
        bdr3_df = zillow_data['zhvi_bdr3'][['RegionName', 'bdr3']].copy()
        if 'RegionName' in df.columns:
            df = df.drop(columns=['RegionName'])
        df = df.merge(bdr3_df, left_on='zip_str', right_on='RegionName', how='left', suffixes=('', '_bdr3'))

    if 'zhvi_bdr4' in zillow_data:
        bdr4_df = zillow_data['zhvi_bdr4'][['RegionName', 'bdr4']].copy()
        if 'RegionName' in df.columns:
            df = df.drop(columns=['RegionName'])
        df = df.merge(bdr4_df, left_on='zip_str', right_on='RegionName', how='left', suffixes=('', '_bdr4'))

    # Create zhvi_used
    df['zhvi_used'] = df['zhvi_latest']
    if 'bdr3' in df.columns:
        mask_3br = (df['beds'] == 3) & df['bdr3'].notna()
        df.loc[mask_3br, 'zhvi_used'] = df.loc[mask_3br, 'bdr3']
    if 'bdr4' in df.columns:
        mask_4br = (df['beds'] == 4) & df['bdr4'].notna()
        df.loc[mask_4br, 'zhvi_used'] = df.loc[mask_4br, 'bdr4']

    if 'zori_zip' in zillow_data:
        zori_df = zillow_data['zori_zip'][['RegionName', 'zori_latest']].copy()
        if 'RegionName' in df.columns:
            df = df.drop(columns=['RegionName'])
        df = df.merge(zori_df, left_on='zip_str', right_on='RegionName', how='left', suffixes=('', '_zori'))
        df['rent_used'] = df['zori_latest']
    else:
        df['rent_used'] = np.nan
        
    df['price_per_sqft'] = df['price'] / df['sqft']

    # Create targets
    df['target_arv'] = df['zhvi_used'] * 0.90
    df['target_rent'] = df['rent_used'].fillna(df['zhvi_used'] * 0.008)
    df['target_yield'] = (df['target_rent'] * 12) / df['price'] * 100

    keep = ['property_id','address','zip','city','county','price','beds','baths','sqft','price_per_sqft',
            'zhvi_used', 'rent_used', 'target_arv', 'target_rent', 'target_yield']
    
    final_df = df[[col for col in keep if col in df.columns]]

    final_df.to_csv(config.FEATURES_CSV, index=False)
    print(f"  -> Saved {len(final_df)} properties with new features to {config.FEATURES_CSV.name}")

if __name__ == "__main__":
    run(force=True)
