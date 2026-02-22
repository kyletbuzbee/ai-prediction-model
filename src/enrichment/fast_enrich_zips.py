#!/usr/bin/env python3
"""
fast_enrich_zips.py — Fast ZIP-Level Market Data Enrichment

Replaces the slow scan_and_extract_east_texas.py for the main pipeline.
Produces enriched_east_tx.csv by direct ZIP-code merging from Zillow CSVs.
Runs in seconds vs hours.

Output columns match what simple_v2.py expects:
  property_id, address, zip, city, county, metro, neighborhood, event_date,
  zhvi_latest, zhvi_3mo_pct, zhvi_12mo_pct, rent_latest,
  median_sale_12mo, sales_count_12mo, inventory_latest, mortgage_payment_latest
"""
import os
import re
import pandas as pd
import numpy as np

PROPS   = "properties.csv"
OUT     = "enriched_east_tx.csv"
DATA    = "data_folder"

# Zillow files
ZHVI_FILE      = f"{DATA}/Zip_zhvi_uc_sfr_tier_0.33_0.67_sm_sa_month.csv"
ZORI_FILE      = f"{DATA}/Zip_zori_uc_sfrcondomfr_sm_sa_month.csv"
GROWTH_FILE    = f"{DATA}/Zip_zhvf_growth_uc_sfrcondo_tier_0.33_0.67_sm_sa_month.csv"
INVENTORY_FILE = f"{DATA}/for-sale-inventory.csv"
MEDIAN_FILE    = f"{DATA}/Metro_median_sale_price_uc_sfrcondo_week.csv"


def load_latest_by_zip(filepath, value_col_name):
    """Load a Zillow ZIP time-series file and return latest value per ZIP."""
    if not os.path.exists(filepath):
        print(f"  [SKIP] {os.path.basename(filepath)} not found")
        return pd.DataFrame(columns=['zip', value_col_name])
    
    df = pd.read_csv(filepath, dtype=str)
    
    # Normalize ZIP column
    zip_col = None
    for c in ['RegionName', 'regionname', 'Zip', 'zip']:
        if c in df.columns:
            zip_col = c
            break
    if zip_col is None:
        print(f"  [SKIP] {os.path.basename(filepath)} - no ZIP column")
        return pd.DataFrame(columns=['zip', value_col_name])
    
    df['zip'] = df[zip_col].astype(str).str.zfill(5)
    
    # Find date columns and get latest
    date_cols = [c for c in df.columns if re.match(r'\d{4}-\d{2}-\d{2}', str(c))]
    if not date_cols:
        print(f"  [SKIP] {os.path.basename(filepath)} - no date columns")
        return pd.DataFrame(columns=['zip', value_col_name])
    
    # Get latest non-null date columns
    latest_col = date_cols[-1]
    df[value_col_name] = pd.to_numeric(df[latest_col], errors='coerce')
    
    # For growth files, also compute 3mo and 12mo pct from multiple date cols
    result = df[['zip', value_col_name]].dropna(subset=[value_col_name])
    print(f"  Loaded {os.path.basename(filepath)}: {len(result)} ZIP codes")
    return result


def load_zhvi_with_changes(filepath):
    """Load ZHVI and compute 3-month and 12-month pct changes."""
    if not os.path.exists(filepath):
        return pd.DataFrame(columns=['zip', 'zhvi_latest', 'zhvi_3mo_pct', 'zhvi_12mo_pct'])
    
    df = pd.read_csv(filepath, dtype=str)
    zip_col = None
    for c in ['RegionName', 'regionname']:
        if c in df.columns:
            zip_col = c
            break
    if zip_col is None:
        return pd.DataFrame(columns=['zip', 'zhvi_latest', 'zhvi_3mo_pct', 'zhvi_12mo_pct'])
    
    df['zip'] = df[zip_col].astype(str).str.zfill(5)
    date_cols = sorted([c for c in df.columns if re.match(r'\d{4}-\d{2}-\d{2}', str(c))])
    if len(date_cols) < 13:
        return pd.DataFrame(columns=['zip', 'zhvi_latest', 'zhvi_3mo_pct', 'zhvi_12mo_pct'])
    
    latest   = date_cols[-1]
    mo3_ago  = date_cols[-4] if len(date_cols) >= 4 else date_cols[0]
    mo12_ago = date_cols[-13] if len(date_cols) >= 13 else date_cols[0]
    
    df['zhvi_latest']   = pd.to_numeric(df[latest], errors='coerce')
    df['zhvi_3mo_prev'] = pd.to_numeric(df[mo3_ago], errors='coerce')
    df['zhvi_12mo_prev']= pd.to_numeric(df[mo12_ago], errors='coerce')
    
    df['zhvi_3mo_pct']  = ((df['zhvi_latest'] - df['zhvi_3mo_prev'])  / df['zhvi_3mo_prev']  * 100).round(2)
    df['zhvi_12mo_pct'] = ((df['zhvi_latest'] - df['zhvi_12mo_prev']) / df['zhvi_12mo_prev'] * 100).round(2)
    
    result = df[['zip', 'zhvi_latest', 'zhvi_3mo_pct', 'zhvi_12mo_pct']].dropna(subset=['zhvi_latest'])
    print(f"  Loaded ZHVI: {len(result)} ZIP codes with 3mo/12mo changes")
    return result


def main():
    if not os.path.exists(PROPS):
        raise SystemExit(f"Missing {PROPS} - run combine_data.py first")
    
    print("Loading properties...")
    props = pd.read_csv(PROPS, dtype=str)
    props['zip'] = props['zip'].astype(str).str.replace(r'\.0$', '', regex=True).str.zfill(5).replace('00000', None)
    print(f"  {len(props)} properties, {props['zip'].notna().sum()} with ZIP codes")
    
    print("\nLoading Zillow market data...")
    
    # ZHVI (home values) with 3mo/12mo changes
    zhvi = load_zhvi_with_changes(ZHVI_FILE)
    
    # ZORI (rent index)
    zori = load_latest_by_zip(ZORI_FILE, 'rent_latest')
    
    # Growth forecast
    growth = load_latest_by_zip(GROWTH_FILE, 'growth_pct_zip')
    
    print("\nMerging market data to properties by ZIP...")
    
    # Start with properties (keep all fields needed downstream)
    out = props[['property_id', 'address', 'zip', 'city', 'county', 'metro', 
                 'neighborhood', 'event_date']].copy()
    
    # Merge ZHVI
    if not zhvi.empty:
        out = out.merge(zhvi, on='zip', how='left')
    else:
        out['zhvi_latest'] = None
        out['zhvi_3mo_pct'] = None
        out['zhvi_12mo_pct'] = None
    
    # Merge ZORI rent
    if not zori.empty:
        out = out.merge(zori, on='zip', how='left')
    else:
        out['rent_latest'] = None
    
    # Add placeholder columns expected by simple_v2.py
    out['median_sale_12mo']       = None
    out['sales_count_12mo']       = None
    out['inventory_latest']       = None
    out['mortgage_payment_latest']= None
    
    # Drop completely empty ZIPs (no market data at all)
    has_data = out['zhvi_latest'].notna() | out['rent_latest'].notna()
    print(f"\n  Properties with ZIP-matched market data: {has_data.sum()} / {len(out)}")
    
    # County from ZIP if missing (use property_detail_enricher's ZIP_TO_COUNTY map)
    try:
        from property_detail_enricher import ZIP_TO_COUNTY
        mask = out['county'].isna() | (out['county'] == 'nan') | (out['county'] == '')
        out.loc[mask, 'county'] = out.loc[mask, 'zip'].map(ZIP_TO_COUNTY)
        print(f"  Counties resolved from ZIP: {out['county'].notna().sum()} / {len(out)}")
    except Exception:
        pass
    
    out.to_csv(OUT, index=False)
    print(f"\nWrote {OUT} ({len(out)} rows)")
    print("Columns:", list(out.columns))


if __name__ == "__main__":
    main()
