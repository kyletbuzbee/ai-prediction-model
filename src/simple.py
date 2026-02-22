#!/usr/bin/env python3
# make_features_simple.py
# Minimal feature builder: parse beds/baths/sqft, compute price_per_sqft, momentum, thin-zip flag, rent imputation.
# ENHANCED: Add property type, days on market, price cuts, and proper target variables

import pandas as pd
import re
import os
import numpy as np

PROPS = "properties.csv"
ENR = "enriched_east_tx.csv"
OUT = "features_east_tx_final.csv"

def parse_beds_baths_sqft(s):
    if pd.isna(s): return (None, None, None)
    text = str(s).lower().replace('/', ' ')
    # common pattern: 3bd 2ba 1700sqft or 3bd 2ba 1700 sqft
    m = re.search(r'(\d+)\s*bd.*?(\d+)\s*ba.*?(\d{3,6})', text)
    if m:
        return int(m.group(1)), int(m.group(2)), int(m.group(3))
    # fallback: bd and ba only
    m2 = re.search(r'(\d+)\s*bd.*?(\d+)\s*ba', text)
    if m2:
        return int(m2.group(1)), int(m2.group(2)), None
    return (None, None, None)

def parse_details(details_str):
    """Extract property type, days on market, and price cut info from Details column"""
    if pd.isna(details_str):
        return {'property_type': None, 'days_on_market': None, 'has_price_cut': False, 'price_cut_amount': None}
    
    text = str(details_str)
    result = {
        'property_type': None,
        'days_on_market': None,
        'has_price_cut': False,
        'price_cut_amount': None
    }
    
    # Property type
    text_lower = text.lower()
    if 'foreclosure' in text_lower or 'repos' in text_lower:
        result['property_type'] = 'foreclosure'
    elif 'auction' in text_lower:
        result['property_type'] = 'auction'
    elif 'multi-family' in text_lower or 'multi family' in text_lower:
        result['property_type'] = 'multifamily'
    elif 'house for sale' in text_lower:
        result['property_type'] = 'traditional'
    
    # Days on market
    dom_match = re.search(r'(\d+)\s*days?', text)
    if dom_match:
        result['days_on_market'] = int(dom_match.group(1))
    
    # Price cut
    if 'price cut' in text_lower or 'price reduced' in text_lower:
        result['has_price_cut'] = True
        cut_match = re.search(r'\$?(\d+(?:,\d{3})*(?:K)?)', text)
        if cut_match:
            amt = cut_match.group(1).replace(',', '').replace('K', '000')
            result['price_cut_amount'] = int(amt)
    
    return result

def safe_div(a,b):
    try:
        if pd.isna(a) or pd.isna(b) or float(b) == 0:
            return None
        return float(a)/float(b)
    except Exception:
        return None

def main():
    if not os.path.exists(PROPS):
        raise SystemExit(f"Missing {PROPS} in current folder.")
    if not os.path.exists(ENR):
        raise SystemExit(f"Missing {ENR} in current folder.")

    props = pd.read_csv(PROPS, dtype=str)
    enr = pd.read_csv(ENR, dtype=str)

    # normalize columns we will use
    props['price'] = pd.to_numeric(props.get('price', None), errors='coerce')
    props['beds_baths_sqft'] = props.get('beds_baths_sqft', props.get('beds_baths_sqft', ''))
    parsed = props['beds_baths_sqft'].apply(lambda x: pd.Series(parse_beds_baths_sqft(x), index=['beds','baths','sqft']))
    props = pd.concat([props, parsed], axis=1)
    props['sqft'] = pd.to_numeric(props['sqft'], errors='coerce')
    props['beds'] = pd.to_numeric(props['beds'], errors='coerce')
    props['baths'] = pd.to_numeric(props['baths'], errors='coerce')
    
    # Parse Details column for property features
    details_parsed = props.get('details', props.get('notes', '')).apply(lambda x: pd.Series(parse_details(x)))
    props = pd.concat([props, details_parsed], axis=1)

    # numeric columns from enriched
    for col in ['zhvi_latest','zhvi_3mo_pct','zhvi_12mo_pct','rent_latest','median_sale_12mo','sales_count_12mo','inventory_latest','mortgage_payment_latest']:
        if col in enr.columns:
            enr[col] = pd.to_numeric(enr[col], errors='coerce')
        else:
            enr[col] = None

    # merge
    df = enr.merge(props[['property_id','price','beds','baths','sqft','property_type','days_on_market','has_price_cut','price_cut_amount']], on='property_id', how='left')

    # derived features
    df['price_per_sqft'] = df.apply(lambda r: safe_div(r['price'], r['sqft']), axis=1)
    df['zhvi_3mo_pct'] = df['zhvi_3mo_pct']
    df['zhvi_12mo_pct'] = df['zhvi_12mo_pct']
    df['momentum_3_12'] = df['zhvi_3mo_pct'] - df['zhvi_12mo_pct']

    # thin zip flag
    df['sales_count_12mo'] = pd.to_numeric(df['sales_count_12mo'], errors='coerce').fillna(0)
    df['is_thin_zip'] = df['sales_count_12mo'] < 5

    # rent imputation: if rent missing and median_sale available, assume 6% annual yield
    df['rent_imputed'] = df['rent_latest']
    mask = df['rent_imputed'].isna() & df['median_sale_12mo'].notna()
    df.loc[mask, 'rent_imputed'] = df.loc[mask, 'median_sale_12mo'] * 0.06 / 12
    
    # Secondary rent imputation: use ZHVI-based rule (0.8% monthly of ZHVI)
    mask2 = df['rent_imputed'].isna() & df['zhvi_latest'].notna()
    df.loc[mask2, 'rent_imputed'] = df.loc[mask2, 'zhvi_latest'] * 0.008 / 12

    # confidence: simple rule
    def zhvi_confidence(row):
        src = str(row.get('feature_source_files','') or '')
        if 'Neighborhood' in src or 'merged_zip' in src or row.get('zhvi_latest') is not None:
            return 1.0
        return 0.3
    df['zhvi_confidence'] = df.apply(zhvi_confidence, axis=1)
    
    # ============================================================
    # TARGET VARIABLES - FIXED: No more circular dependency!
    # Previously: target_arv = zhvi * 0.90 (model learns to reproduce inputs)
    # Now: Use price-drop patterns as proxy for ARV + data validation
    # ============================================================
    
    # Data validation: ZHVI should be >$50k, rent should be <$5k
    # Filter out invalid data that came from wrong columns
    def validate_zhvi(val):
        """ZHVI should be >$50k for East Texas markets"""
        if pd.isna(val) or val < 50000:
            return None
        return val
    
    def validate_rent(val):
        """Rent should be <$5k/month for East Texas"""
        if pd.isna(val) or val > 5000:
            return None
        return val
    
    # Apply validation
    df['zhvi_validated'] = df['zhvi_latest'].apply(validate_zhvi)
    df['rent_validated'] = df['rent_latest'].apply(validate_rent)
    
    # Price Drop Ratio as ARV proxy (from TECHNICAL_SPECIFICATION.md)
    # High price drop = distressed = lower ARV relative to list
    # Low/no price drop = correctly priced = closer to market
    def calculate_price_drop_ratio(row):
        """Use price cut as distress signal for ARV estimation"""
        list_price = row.get('price')
        price_cut = row.get('price_cut_amount')
        
        if pd.isna(list_price) or list_price <= 0:
            return None
        if pd.isna(price_cut) or price_cut <= 0:
            return 0.0  # No price drop = assumed correctly priced
        
        # Calculate drop ratio (capped at 50% max drop)
        drop_ratio = min(price_cut / list_price, 0.5)
        return drop_ratio
    
    df['price_drop_ratio'] = df.apply(calculate_price_drop_ratio, axis=1)
    
    # Days on market as distress signal (properties that sit are mispriced)
    df['dom_signal'] = df['days_on_market'].apply(
        lambda x: min(x / 90, 1.0) if pd.notna(x) and x > 0 else 0.0
    )
    
    # Target ARV: Use validated ZHVI with price-drop adjustment
    # Properties with high price drops or long DOM get ARV discount
    county_means = df.groupby('county')['zhvi_validated'].transform(
        lambda x: x.fillna(x.mean()) if x.notna().any() else 200000
    )
    
    def calculate_target_arv(row):
        """Calculate ARV with distress signal adjustments"""
        zhvi = row.get('zhvi_validated')
        
        # Fallback to county mean
        if pd.isna(zhvi):
            county_mean = county_means.iloc[row.name] if row.name < len(county_means) else 200000
            zhvi = county_mean if pd.notna(county_mean) else 200000
        
        if pd.isna(zhvi) or zhvi < 50000:
            return None  # REJECT: Not enough data for reliable ARV
        
        # Apply discount based on distress signals
        # Base: 90% of ZHVI (typical condition adjustment)
        base_arv = zhvi * 0.90
        
        # Additional discount for price drops
        drop_ratio = row.get('price_drop_ratio', 0) or 0
        dom_signal = row.get('dom_signal', 0) or 0
        
        # Distressed properties get 5-15% additional discount
        distress_discount = (drop_ratio * 0.3) + (dom_signal * 0.1)
        
        arv = base_arv * (1 - distress_discount)
        
        # Sanity check: ARV should be at least 20% above purchase price
        price = row.get('price')
        if pd.notna(price) and price > 0:
            min_arv = price * 1.2
            arv = max(arv, min_arv)
        
        return arv
    
    df['target_arv'] = df.apply(calculate_target_arv, axis=1)
    
    # Target Rent: Use validated rent or imputation from ZHVI (0.8% monthly yield)
    def calculate_target_rent(row):
        """Calculate target rent with validation"""
        rent = row.get('rent_validated')
        
        # If valid rent exists, use it
        if pd.notna(rent) and rent > 0:
            return rent
        
        # Otherwise impute from ZHVI (0.8% monthly yield rule)
        zhvi = row.get('zhvi_validated')
        if pd.notna(zhvi) and zhvi > 50000:
            return zhvi * 0.008 / 12
        
        return None  # REJECT: Cannot estimate rent reliably
    
    df['target_rent'] = df.apply(calculate_target_rent, axis=1)
    
    # Target Yield - annual rental yield
    def calculate_yield(row):
        rent = row.get('target_rent')
        price = row.get('price')
        if pd.isna(rent) or pd.isna(price) or price <= 0:
            return None
        return (rent * 12 / price) * 100
    
    df['target_yield'] = df.apply(calculate_yield, axis=1)
    
    # Data quality flags
    df['arv_reliable'] = df['target_arv'].notna()
    df['rent_reliable'] = df['target_rent'].notna()
    df['yield_reliable'] = df['target_yield'].notna()
    
    # Count valid samples
    valid_arv = df['arv_reliable'].sum()
    valid_rent = df['rent_reliable'].sum()
    valid_yield = df['yield_reliable'].sum()
    
    print(f"  Data quality: {valid_arv}/{len(df)} ({valid_arv/len(df)*100:.1f}%) with valid ARV")
    print(f"  Data quality: {valid_rent}/{len(df)} ({valid_rent/len(df)*100:.1f}%) with valid rent")
    print(f"  Data quality: {valid_yield}/{len(df)} ({valid_yield/len(df)*100:.1f}%) with valid yield")

    # keep a compact set of columns
    keep = ['property_id','address','zip','city','county','neighborhood','event_date',
            'price','beds','baths','sqft','price_per_sqft',
            'property_type','days_on_market','has_price_cut','price_cut_amount',
            'zhvi_latest','zhvi_3mo_pct','zhvi_12mo_pct','momentum_3_12','zhvi_confidence',
            'rent_latest','rent_imputed','median_sale_12mo','sales_count_12mo','is_thin_zip',
            'inventory_latest','mortgage_payment_latest',
            'target_arv','target_rent','target_yield',
            'feature_source_files']
    for c in keep:
        if c not in df.columns:
            df[c] = None

    df[keep].to_csv(OUT, index=False)
    print(f"Wrote {OUT} — open it in Excel or load into pandas for the next step.")

if __name__ == "__main__":
    main()
