#!/usr/bin/env python3
"""
consolidate_training_data.py
Combines all data sources into clean training data for the BRRR model.
"""
import pandas as pd
import numpy as np
import os
import warnings
warnings.filterwarnings('ignore')

DATA_DIR = "data_folder"
OUTPUT_FILE = "data_folder/brrr_training_consolidated.csv"

# ============= LOADERS =============

def load_properties():
    """Load base property data"""
    # Try different sources in priority order
    files = [
        f"{DATA_DIR}/cleaned_texas_training_data.csv",
        f"{DATA_DIR}/brrr_training_enriched.csv", 
        f"{DATA_DIR}/texas_properties_fully_enriched.csv",
    ]
    
    for f in files:
        if os.path.exists(f):
            df = pd.read_csv(f)
            print(f"  Loaded properties: {len(df)} records from {os.path.basename(f)}")
            return df
    
    raise FileNotFoundError("No property data found!")


def load_zhvi():
    """Load ZIP-level ZHVI (Zillow Home Value Index)"""
    path = f"{DATA_DIR}/Zip_zhvi_uc_sfrcondo_tier_0.33_0.67_sm_sa_month.csv"
    if not os.path.exists(path):
        print(f"  Warning: {path} not found")
        return pd.DataFrame()
    
    df = pd.read_csv(path, low_memory=False)
    df = df.rename(columns={'RegionName': 'zip'})
    df['zip'] = pd.to_numeric(df['zip'], errors='coerce')
    
    # Get date columns (most recent)
    date_cols = sorted([c for c in df.columns if c.endswith('-01-31')])
    
    if date_cols:
        latest = date_cols[-1]
        year_ago = date_cols[-13] if len(date_cols) >= 13 else date_cols[0]
        two_yr_ago = date_cols[-25] if len(date_cols) >= 25 else date_cols[0]
        
        result = pd.DataFrame({
            'zip': df['zip'],
            'zhvi_current': df[latest],
            'zhvi_1yr_ago': df[year_ago],
            'zhvi_2yr_ago': df[two_yr_ago],
        })
        
        # Calculate growth rates
        result['zhvi_1yr_growth'] = ((result['zhvi_current'] - result['zhvi_1yr_ago']) / 
                                       result['zhvi_1yr_ago'].replace(0, np.nan)) * 100
        result['zhvi_2yr_growth'] = ((result['zhvi_current'] - result['zhvi_2yr_ago']) / 
                                       result['zhvi_2yr_ago'].replace(0, np.nan)) * 100
        
        result = result.drop_duplicates(subset=['zip'])
        print(f"  Loaded ZHVI: {len(result)} ZIPs")
        return result
    
    return pd.DataFrame()


def load_zori():
    """Load ZIP-level ZORI (Zillow Observed Rent Index)"""
    path = f"{DATA_DIR}/Zip_zori_uc_sfrcondomfr_sm_sa_month.csv"
    if not os.path.exists(path):
        print(f"  Warning: {path} not found")
        return pd.DataFrame()
    
    df = pd.read_csv(path, low_memory=False)
    df = df.rename(columns={'RegionName': 'zip'})
    df['zip'] = pd.to_numeric(df['zip'], errors='coerce')
    
    date_cols = sorted([c for c in df.columns if c.endswith('-01-31')])
    
    if date_cols:
        latest = date_cols[-1]
        year_ago = date_cols[-13] if len(date_cols) >= 13 else date_cols[0]
        
        result = pd.DataFrame({
            'zip': df['zip'],
            'zori_current': df[latest],
            'zori_1yr_ago': df[year_ago],
        })
        
        result['zori_1yr_growth'] = ((result['zori_current'] - result['zori_1yr_ago']) / 
                                      result['zori_1yr_ago'].replace(0, np.nan)) * 100
        
        result = result.drop_duplicates(subset=['zip'])
        print(f"  Loaded ZORI: {len(result)} ZIPs")
        return result
    
    return pd.DataFrame()


def load_rent_data():
    """Load rent growth and forecasts"""
    rent_growth_path = f"{DATA_DIR}/rent-growth.csv"
    forecasts_path = f"{DATA_DIR}/rental-forecasts-sfr.csv"
    
    results = {}
    
    if os.path.exists(rent_growth_path):
        df = pd.read_csv(rent_growth_path, low_memory=False)
        # Get most recent forecast column
        date_cols = sorted([c for c in df.columns if c.startswith('20')])
        if date_cols:
            df['rent_growth'] = df[date_cols[-1]]
            results['rent_growth'] = df[['RegionName', 'rent_growth']].drop_duplicates(subset=['RegionName'])
            results['rent_growth'] = results['rent_growth'].rename(columns={'RegionName': 'region'})
            print(f"  Loaded rent growth: {len(results['rent_growth'])} regions")
    
    return results


def load_fhfa_hpi():
    """Load FHFA House Price Index"""
    path = f"{DATA_DIR}/FHFA - County.csv"
    if not os.path.exists(path):
        return pd.DataFrame()
    
    try:
        df = pd.read_csv(path)
        if 'FIPS code' in df.columns and 'HPI' in df.columns:
            df['fips_code'] = pd.to_numeric(df['FIPS code'], errors='coerce')
            # Get latest year
            if 'Year' in df.columns:
                latest = df['Year'].max()
                df_latest = df[df['Year'] == latest][['fips_code', 'HPI', 'Annual Change (%)']]
                print(f"  Loaded FHFA HPI: {len(df_latest)} counties")
                return df_latest
    except Exception as e:
        print(f"  Warning loading FHFA: {e}")
    
    return pd.DataFrame()


# ============= MAIN =============

def consolidate():
    """Consolidate all data sources"""
    
    print("="*60)
    print("CONSOLIDATING TRAINING DATA")
    print("="*60)
    
    # Step 1: Load properties
    print("\n[1/5] Loading property data...")
    df = load_properties()
    original_cols = list(df.columns)
    print(f"  Starting with {len(df)} properties")
    
    # Step 2: Enrich with ZHVI
    print("\n[2/5] Enriching with ZHVI...")
    zhvi = load_zhvi()
    if not zhvi.empty:
        zhvi['zip'] = zhvi['zip'].astype(int)
        df['zip_int'] = df['zip'].astype(int)
        df = df.merge(zhvi, left_on='zip_int', right_on='zip', how='left', suffixes=('', '_zhvi'))
        df = df.drop(columns=['zip_int'], errors='ignore')
        print(f"  Matched ZHVI: {df['zhvi_current'].notna().sum()} properties")
    
    # Step 3: Enrich with ZORI  
    print("\n[3/5] Enriching with ZORI...")
    zori = load_zori()
    if not zori.empty:
        zori['zip'] = zori['zip'].astype(int)
        df['zip_int'] = df['zip'].astype(int)
        df = df.merge(zori, left_on='zip_int', right_on='zip', how='left', suffixes=('', '_zori'))
        df = df.drop(columns=['zip_int'], errors='ignore')
        print(f"  Matched ZORI: {df['zori_current'].notna().sum()} properties")
    
    # Step 4: Create derived features
    print("\n[4/5] Creating derived features...")
    
    # Price per sqft
    if 'price' in df.columns and 'sqft' in df.columns:
        df['price_per_sqft'] = df['price'] / df['sqft'].replace(0, np.nan)
        df['price_per_sqft'] = df['price_per_sqft'].fillna(0)
    
    # Best rent estimate (ZORI is already monthly rent, NOT per sqft)
    # CRITICAL FIX: ZORI is already total monthly rent!
    if 'zori_current' in df.columns:
        df['best_rent'] = df['zori_current']
    else:
        df['best_rent'] = 1500  # default
    
    # Fill missing values
    df['zhvi_current'] = df['zhvi_current'].fillna(df.get('price', 250000) * 1.1)
    df['zori_current'] = df['zori_current'].fillna(1500)
    
    # Census defaults (if missing)
    census_defaults = {
        'census_median_home_value': 200000,
        'census_median_gross_rent': 1200,
        'census_median_hh_income': 60000,
    }
    for col, val in census_defaults.items():
        if col not in df.columns:
            df[col] = val
    
    # Step 5: Build target variables
    print("\n[5/5] Building target variables...")
    
    # ARV target: Use ZHVI as After Repair Value
    df['target_arv'] = df['zhvi_current']
    
    # Rent target: Use ZORI (already monthly rent!)
    df['target_rent'] = df['zori_current']
    
    # Yield: (annual rent / price) * 100
    df['target_yield'] = (df['target_rent'] * 12) / df['price'].replace(0, np.nan) * 100
    
    # Cap unrealistic yields
    df['target_yield'] = df['target_yield'].clip(0, 50)
    
    # Fill any remaining NaNs
    df = df.fillna(0)
    
    # Final cleanup
    # Select useful columns (drop redundant/intermediate columns)
    keep_cols = [
        'address', 'city', 'zip', 'price', 'beds', 'baths', 'sqft', 'stories',
        'fips_code', 'county',
        'zhvi_current', 'zhvi_1yr_ago', 'zhvi_2yr_ago', 
        'zhvi_1yr_growth', 'zhvi_2yr_growth',
        'zori_current', 'zori_1yr_ago', 'zori_1yr_growth',
        'price_per_sqft', 'best_rent',
        'census_median_home_value', 'census_median_gross_rent', 'census_median_hh_income',
        'target_arv', 'target_rent', 'target_yield'
    ]
    
    # Only keep columns that exist
    keep_cols = [c for c in keep_cols if c in df.columns]
    df = df[keep_cols]
    
    # Remove duplicates
    df = df.drop_duplicates(subset=['address', 'zip', 'price'])
    
    # Save
    df.to_csv(OUTPUT_FILE, index=False)
    
    print("\n" + "="*60)
    print("CONSOLIDATION COMPLETE")
    print("="*60)
    print(f"  Output: {OUTPUT_FILE}")
    print(f"  Total records: {len(df)}")
    print(f"  Columns: {len(df.columns)}")
    
    print("\n=== DATA SUMMARY ===")
    print(f"  Price range: ${df['price'].min():,.0f} - ${df['price'].max():,.0f}")
    print(f"  Avg price: ${df['price'].mean():,.0f}")
    print(f"  Avg sqft: {df['sqft'].mean():,.0f}")
    print(f"  Avg rent: ${df['target_rent'].mean():,.0f}/mo")
    print(f"  Avg yield: {df['target_yield'].mean():.1f}%")
    
    print("\n=== TARGET VARIABLES ===")
    print(f"  target_arv: Mean=${df['target_arv'].mean():,.0f}")
    print(f"  target_rent: Mean=${df['target_rent'].mean():,.0f}/mo")
    print(f"  target_yield: Mean={df['target_yield'].mean():.1f}%")
    
    # Data quality check
    print("\n=== DATA QUALITY ===")
    print(f"  Missing prices: {(df['price'] == 0).sum()}")
    print(f"  Missing ZHVI: {df['zhvi_current'].isna().sum()}")
    print(f"  Missing ZORI: {df['zori_current'].isna().sum()}")
    print(f"  Unrealistic yield (>30%): {(df['target_yield'] > 30).sum()}")
    
    return df


if __name__ == "__main__":
    df = consolidate()
    print("\nReady to train! Run: python unified_brrr_model.py")
