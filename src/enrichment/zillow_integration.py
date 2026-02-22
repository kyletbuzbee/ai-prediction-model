#!/usr/bin/env python3
"""
Enhanced Data Integration Module
Integrates Zillow ZHVI, ZORI, HUD FMR, rental forecasts, and rent growth data
"""
import pandas as pd
import numpy as np
import os
import re
from datetime import datetime

def load_zillow_zhvi_by_zip(filepath='Zip_zhvi_uc_sfrcondo_tier_0.33_0.67_sm_sa_month.csv'):
    """Load and process ZIP-level Zillow Home Value Index"""
    if not os.path.exists(filepath):
        print(f"  File not found: {filepath}")
        return None
    
    df = pd.read_csv(filepath)
    
    date_cols = [c for c in df.columns if '-' in c and len(c) == 10 and c[4] == '-']
    if not date_cols:
        return None
    
    date_cols_sorted = sorted(date_cols, key=lambda x: datetime.strptime(x, '%Y-%m-%d'))
    latest_date = date_cols_sorted[-1]
    year_ago = date_cols_sorted[-12] if len(date_cols_sorted) >= 12 else date_cols_sorted[0]
    two_years_ago = date_cols_sorted[-24] if len(date_cols_sorted) >= 24 else date_cols_sorted[0]
    
    result = df[['RegionName', 'State', 'City', 'Metro', 'CountyName', latest_date, year_ago, two_years_ago]].copy()
    result.columns = ['zip', 'state', 'city', 'metro', 'county', 'zhvi_current', 'zhvi_1yr_ago', 'zhvi_2yr_ago']
    result['zip'] = pd.to_numeric(result['zip'], errors='coerce')
    
    return result


def load_zillow_rent_by_zip(filepath='Zip_zori_uc_sfrcondomfr_sm_sa_month.csv'):
    """Load and process ZIP-level Zillow Observed Rent Index"""
    if not os.path.exists(filepath):
        print(f"  File not found: {filepath}")
        return None
    
    df = pd.read_csv(filepath)
    
    date_cols = [c for c in df.columns if '-' in c and len(c) == 10 and c[4] == '-']
    if not date_cols:
        return None
    
    date_cols_sorted = sorted(date_cols, key=lambda x: datetime.strptime(x, '%Y-%m-%d'))
    latest_date = date_cols_sorted[-1]
    year_ago = date_cols_sorted[-12] if len(date_cols_sorted) >= 12 else date_cols_sorted[0]
    
    result = df[['RegionName', 'State', 'City', 'Metro', latest_date, year_ago]].copy()
    result.columns = ['zip', 'state', 'city', 'metro', 'zori_current', 'zori_1yr_ago']
    result['zip'] = pd.to_numeric(result['zip'], errors='coerce')
    
    return result


def load_zillow_zhvi_by_county(filepath='County_zhvi_uc_sfr_tier_0.33_0.67_sm_sa_month.csv'):
    """Load and process county-level Zillow Home Value Index"""
    if not os.path.exists(filepath):
        return None
    
    df = pd.read_csv(filepath)
    
    date_cols = [c for c in df.columns if '-' in c and len(c) == 10 and c[4] == '-']
    if not date_cols:
        return None
    
    date_cols_sorted = sorted(date_cols, key=lambda x: datetime.strptime(x, '%Y-%m-%d'))
    latest_date = date_cols_sorted[-1]
    year_ago = date_cols_sorted[-12] if len(date_cols_sorted) >= 12 else date_cols_sorted[0]
    
    result = df[['RegionName', 'State', 'StateCodeFIPS', 'MunicipalCodeFIPS', latest_date, year_ago]].copy()
    result.columns = ['county_name', 'state', 'state_fips', 'county_fips', 'county_zhvi_current', 'county_zhvi_1yr_ago']
    result['fips_code'] = result['state_fips'].astype(str).str.zfill(2) + result['county_fips'].astype(str).str.zfill(3)
    
    return result


def load_fmr_data(filepath='FMR 2025-texas - 2026.csv'):
    """Load HUD Fair Market Rent data by county"""
    if not os.path.exists(filepath):
        print(f"  File not found: {filepath}")
        return None
    
    try:
        # Read the local area section (after the metro section)
        df = pd.read_csv(filepath, skiprows=49)
        df.columns = ['county', 'metro_area', 'efficiency', 'one_bedroom', 'two_bedroom', 
                      'three_bedroom', 'four_bedroom', 'fmr_percentile']
        
        # Skip header row
        df = df.iloc[1:].reset_index(drop=True)
        
        def parse_fmr(val):
            if pd.isna(val):
                return None
            val = str(val).replace('$', '').replace(',', '').strip()
            try:
                return float(val)
            except:
                return None
        
        for col in ['two_bedroom', 'three_bedroom', 'four_bedroom']:
            df[f'fmr_{col}'] = df[col].apply(parse_fmr)
        
        county_fmr = df[['county', 'fmr_two_bedroom', 'fmr_three_bedroom', 'fmr_four_bedroom']].copy()
        county_fmr.columns = ['county', 'fmr_2br', 'fmr_3br', 'fmr_4br']
        
        return county_fmr
    except Exception as e:
        print(f"Error loading FMR: {e}")
        return None


def load_rental_forecasts(filepath='rental-forecasts-sfr.csv'):
    """Load rental forecast data"""
    if not os.path.exists(filepath):
        return None
    
    try:
        df = pd.read_csv(filepath)
        
        base_cols = ['RegionID', 'SizeRank', 'RegionName', 'RegionType', 'BaseDate']
        forecast_cols = [c for c in df.columns if c not in base_cols]
        
        if not forecast_cols:
            return None
        
        latest_forecast = sorted(forecast_cols, key=lambda x: datetime.strptime(x, '%Y-%m-%d'))[-1] if forecast_cols else None
        
        result = df[['RegionName', latest_forecast]].copy() if latest_forecast else None
        if result is not None:
            result.columns = ['metro', 'rent_forecast']
        
        return result
    except Exception as e:
        print(f"Error loading forecasts: {e}")
        return None


def load_rent_growth(filepath='rent-growth.csv'):
    """Load rent growth data"""
    if not os.path.exists(filepath):
        return None
    
    try:
        df = pd.read_csv(filepath)
        
        # Get growth columns (future dates)
        base_cols = ['RegionID', 'SizeRank', 'RegionName', 'RegionType', 'BaseDate']
        growth_cols = [c for c in df.columns if c not in base_cols]
        
        if not growth_cols:
            return None
        
        # Get latest growth percentage
        latest_col = sorted(growth_cols, key=lambda x: datetime.strptime(x, '%Y-%m-%d'))[-1]
        
        result = df[['RegionName', 'RegionType', latest_col]].copy()
        result.columns = ['region', 'region_type', 'rent_growth_pct']
        
        return result
    except Exception as e:
        print(f"Error loading rent growth: {e}")
        return None


def load_additional_listings(filepath='real_estate_texas_500_2024.csv'):
    """Load additional property listings"""
    if not os.path.exists(filepath):
        return None
    
    try:
        df = pd.read_csv(filepath)
        
        def extract_zip(url):
            if pd.isna(url):
                return None
            match = re.search(r'_(\d{5})_', str(url))
            return int(match.group(1)) if match else None
        
        df['zip'] = df['url'].apply(extract_zip)
        
        keep_cols = ['url', 'status', 'listPrice', 'beds', 'baths_full', 'sqft', 'stories', 'year_built', 'zip', 'sub_type']
        available_cols = [c for c in keep_cols if c in df.columns]
        df = df[available_cols].copy()
        
        df = df.rename(columns={
            'listPrice': 'price',
            'baths_full': 'baths'
        })
        
        print(f"  Loaded {len(df)} additional listings from {filepath}")
        return df
    except Exception as e:
        print(f"Error loading additional listings: {e}")
        return None


def enrich_with_zillow(property_df):
    """Enrich property dataframe with Zillow data"""
    print("Enriching with Zillow ZHVI/ZORI data...")
    
    property_df = property_df.copy()
    
    # Load Zillow data files (prefer the main ones without duplicates)
    zhvi_zip = load_zillow_zhvi_by_zip('Zip_zhvi_uc_sfrcondo_tier_0.33_0.67_sm_sa_month.csv')
    zori_zip = load_zillow_rent_by_zip('Zip_zori_uc_sfrcondomfr_sm_sa_month.csv')
    zhvi_county = load_zillow_zhvi_by_county()
    
    print(f"  ZHVI ZIP: {len(zhvi_zip) if zhvi_zip is not None else 0} records")
    print(f"  ZORI ZIP: {len(zori_zip) if zori_zip is not None else 0} records")
    print(f"  ZHVI County: {len(zhvi_county) if zhvi_county is not None else 0} records")
    
    property_df['zip'] = pd.to_numeric(property_df['zip'], errors='coerce')
    
    # Merge ZHVI by ZIP
    if zhvi_zip is not None:
        zhvi_zip['zip'] = pd.to_numeric(zhvi_zip['zip'], errors='coerce')
        property_df = property_df.merge(
            zhvi_zip[['zip', 'zhvi_current', 'zhvi_1yr_ago', 'zhvi_2yr_ago', 'metro', 'county']],
            on='zip', how='left', suffixes=('', '_zillow')
        )
        
        if 'county_zillow' in property_df.columns:
            property_df['county'] = property_df['county'].fillna(property_df['county_zillow'])
    
    # Merge ZORI by ZIP
    if zori_zip is not None:
        zori_zip['zip'] = pd.to_numeric(zori_zip['zip'], errors='coerce')
        property_df = property_df.merge(
            zori_zip[['zip', 'zori_current', 'zori_1yr_ago']],
            on='zip', how='left'
        )
    
    # Calculate ZHVI growth rates
    if 'zhvi_current' in property_df.columns and 'zhvi_1yr_ago' in property_df.columns:
        property_df['zhvi_1yr_growth'] = np.where(
            property_df['zhvi_1yr_ago'].notna() & (property_df['zhvi_1yr_ago'] != 0),
            (property_df['zhvi_current'] - property_df['zhvi_1yr_ago']) / property_df['zhvi_1yr_ago'] * 100,
            np.nan
        )
    
    if 'zhvi_current' in property_df.columns and 'zhvi_2yr_ago' in property_df.columns:
        property_df['zhvi_2yr_growth'] = np.where(
            property_df['zhvi_2yr_ago'].notna() & (property_df['zhvi_2yr_ago'] != 0),
            (property_df['zhvi_current'] - property_df['zhvi_2yr_ago']) / property_df['zhvi_2yr_ago'] * 100,
            np.nan
        )
    
    # Calculate ZORI growth rates
    if 'zori_current' in property_df.columns and 'zori_1yr_ago' in property_df.columns:
        property_df['zori_1yr_growth'] = np.where(
            property_df['zori_1yr_ago'].notna() & (property_df['zori_1yr_ago'] != 0),
            (property_df['zori_current'] - property_df['zori_1yr_ago']) / property_df['zori_1yr_ago'] * 100,
            np.nan
        )
    
    # Use Zillow as ARV/rent if available
    if 'zhvi_current' in property_df.columns:
        property_df['zillow_arv'] = property_df['zhvi_current']
    if 'zori_current' in property_df.columns:
        property_df['zillow_rent'] = property_df['zori_current']
    
    print(f"  Zillow enrichment complete")
    return property_df


def enrich_with_fmr(property_df):
    """Enrich property dataframe with HUD Fair Market Rent data"""
    print("Enriching with FMR data...")
    
    property_df = property_df.copy()
    
    fmr = load_fmr_data()
    
    if fmr is not None:
        # Clean county names for matching - add County suffix to our data
        property_df['county_clean'] = property_df['county'].astype(str).str.strip() + ' County' if 'county' in property_df.columns else None
        fmr['county_clean'] = fmr['county'].astype(str).str.strip()
        
        property_df = property_df.merge(
            fmr[['county_clean', 'fmr_2br', 'fmr_3br', 'fmr_4br']],
            on='county_clean', how='left'
        )
        
        def get_fmr_by_beds(row):
            beds = row.get('beds', 2)
            if pd.isna(beds):
                return row.get('fmr_2br')
            if beds <= 1:
                return row.get('fmr_2br')
            elif beds == 2:
                return row.get('fmr_2br')
            elif beds == 3:
                return row.get('fmr_3br')
            else:
                return row.get('fmr_4br')
        
        property_df['fmr_estimate'] = property_df.apply(get_fmr_by_beds, axis=1)
        
        matched = property_df['fmr_estimate'].notna().sum()
        print(f"  FMR matched: {matched} properties")
    
    return property_df


def enrich_with_rental_forecasts(property_df):
    """Enrich with rental forecasts and rent growth"""
    print("Enriching with rental forecasts...")
    
    property_df = property_df.copy()
    
    # Load forecasts
    forecasts = load_rental_forecasts()
    if forecasts is not None:
        if 'metro' in property_df.columns:
            property_df['metro_clean'] = property_df['metro'].astype(str).str.strip() if property_df['metro'].dtype == 'object' else None
            forecasts['metro_clean'] = forecasts['metro'].astype(str).str.strip() if forecasts['metro'].dtype == 'object' else None
            
            property_df = property_df.merge(
                forecasts[['metro_clean', 'rent_forecast']],
                left_on='metro_clean', right_on='metro_clean', how='left'
            )
            
            print(f"  Rental forecasts: {property_df['rent_forecast'].notna().sum()} properties matched")
    
    # Load rent growth
    rent_growth = load_rent_growth()
    if rent_growth is not None:
        if 'metro' in property_df.columns:
            property_df['metro_clean'] = property_df['metro'].astype(str).str.strip() if property_df['metro'].dtype == 'object' else None
            rent_growth['metro_clean'] = rent_growth['region'].astype(str).str.strip() if rent_growth['region'].dtype == 'object' else None
            
            property_df = property_df.merge(
                rent_growth[['metro_clean', 'rent_growth_pct']],
                left_on='metro_clean', right_on='metro_clean', how='left'
            )
            
            print(f"  Rent growth: {property_df['rent_growth_pct'].notna().sum()} properties matched")
    
    return property_df


def integrate_all_data(property_df, include_additional_listings=False):
    """Integrate all data sources"""
    print("\n" + "="*60)
    print("INTEGRATING ALL DATA SOURCES")
    print("="*60)
    
    original_count = len(property_df)
    
    # Add additional listings if requested
    if include_additional_listings:
        additional = load_additional_listings()
        if additional is not None:
            property_df = pd.concat([property_df, additional], ignore_index=True, sort=False)
            print(f"Added {len(property_df) - original_count} additional listings")
    
    # Enrich with Zillow
    property_df = enrich_with_zillow(property_df)
    
    # Enrich with FMR
    property_df = enrich_with_fmr(property_df)
    
    # Enrich with forecasts and rent growth
    property_df = enrich_with_rental_forecasts(property_df)
    
    # Calculate composite rent estimate (prefer Zillow, fall back to FMR)
    if 'zillow_rent' in property_df.columns:
        property_df['best_rent_estimate'] = property_df['zillow_rent']
        property_df['best_rent_estimate'] = property_df['best_rent_estimate'].fillna(property_df['fmr_estimate'])
    elif 'fmr_estimate' in property_df.columns:
        property_df['best_rent_estimate'] = property_df['fmr_estimate']
    
    # Calculate composite ARV estimate
    if 'zillow_arv' in property_df.columns:
        property_df['best_arv_estimate'] = property_df['zillow_arv']
    
    print(f"\nTotal properties after integration: {len(property_df)}")
    print("="*60)
    
    return property_df


if __name__ == "__main__":
    print("Testing Data Integration Module...")
    
    test_props = pd.DataFrame({
        'address': ['123 Main St', '456 Oak Ave'],
        'city': ['Longview', 'Tyler'],
        'zip': [75601, 75701],
        'price': [250000, 300000],
        'beds': [3, 4],
        'baths': [2, 2],
        'sqft': [1500, 2000],
        'county': ['Gregg', 'Smith']
    })
    
    enriched = integrate_all_data(test_props)
    print("\nEnriched columns:", [c for c in enriched.columns])
    print("\nSample data:")
    print(enriched[['zip', 'zhvi_current', 'zori_current', 'fmr_estimate', 'zhvi_1yr_growth']].head())
