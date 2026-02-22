import pandas as pd
import re
import hashlib
import sys
import os
from pathlib import Path

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent))

import config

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

def extract_zip(addr):
    if pd.isna(addr): return None
    addr_str = str(addr)
    # First try to match TX ZIP pattern: "TX 12345" or ", TX 12345"
    m = re.search(r'TX\s+(\d{5})', addr_str)
    if m: return m.group(1)
    # Fallback: match any 5-digit number that looks like a ZIP
    m = re.search(r'\b(\d{5})\b', addr_str)
    return m.group(1) if m else None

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

def make_property_id(addr, source):
    h = hashlib.md5(f"{str(addr).strip().lower()}_{source}".encode()).hexdigest()[:8]
    return f"{source.upper()[:3]}_{h}"

def run():
    """
    Combines property data from multiple raw CSV files into a single,
    cleaned and standardized CSV file.
    """
    # Load TOP
    top = pd.read_csv(config.RAW_DATA_DIR / 'BRRR Properties - TOP.csv')
    top = top[top['Property Address'].notna()].copy()
    top['price'] = top['List Price'].apply(clean_price)
    top['city'] = top['City'].str.strip() if 'City' in top.columns else top['Property Address'].apply(extract_city)
    top['beds'], top['baths'], top['sqft'] = zip(*top['Specs'].apply(parse_specs))
    top['source'] = 'TOP'
    top['address'] = top['Property Address']
    top['notes'] = top['Rationale'].fillna('') if 'Rationale' in top.columns else ''
    top['strategy'] = top['Strategy'].fillna('') if 'Strategy' in top.columns else ''
    top['status'] = top['Decision'].fillna('') if 'Decision' in top.columns else ''

    # Load Sheet5
    sheet5 = pd.read_csv(config.RAW_DATA_DIR /'BRRR Properties - Sheet5.csv')
    sheet5 = sheet5[sheet5['address'].notna()].copy()
    sheet5['price'] = sheet5['price'].apply(clean_price)
    sheet5['city'] = sheet5['address'].apply(extract_city)
    sheet5['beds'] = pd.to_numeric(sheet5['beds'], errors='coerce')
    sheet5['baths'] = pd.to_numeric(sheet5['baths'], errors='coerce')
    sheet5['sqft'] = pd.to_numeric(sheet5['sqft'].astype(str).str.replace(',', ''), errors='coerce')
    sheet5['source'] = 'Sheet5'
    sheet5['address'] = sheet5['address']
    sheet5['notes'] = sheet5['status_update'].fillna('') if 'status_update' in sheet5.columns else ''
    sheet5['strategy'] = sheet5['type'].fillna('') if 'type' in sheet5.columns else ''
    sheet5['status'] = ''

    # Load Sheet1
    sheet1 = pd.read_csv(config.RAW_DATA_DIR /'BRRR Properties - Sheet1.csv')
    sheet1 = sheet1[sheet1['Address'].notna()].copy()
    sheet1['price'] = sheet1['Price'].apply(clean_price)
    sheet1['city'] = sheet1['Address'].apply(extract_city)
    sheet1['beds'] = pd.to_numeric(sheet1['Beds'], errors='coerce')
    sheet1['baths'] = pd.to_numeric(sheet1['Baths'], errors='coerce')
    sheet1['sqft'] = pd.to_numeric(sheet1['Sqft'].astype(str).str.replace(',', ''), errors='coerce')
    sheet1['source'] = 'Sheet1'
    sheet1['address'] = sheet1['Address']
    sheet1['notes'] = sheet1['Details'].fillna('') if 'Details' in sheet1.columns else ''
    sheet1['strategy'] = ''
    sheet1['status'] = ''

    # Load Sheet6
    sheet6 = pd.read_csv(config.RAW_DATA_DIR /'BRRR Properties - Sheet6.csv')
    sheet6 = sheet6[sheet6['Address'].notna()].copy()
    sheet6['price'] = sheet6['Price'].apply(clean_price)
    sheet6['city'] = sheet6['Address'].apply(extract_city)
    sheet6['beds'] = pd.to_numeric(sheet6['Beds'], errors='coerce')
    sheet6['baths'] = pd.to_numeric(sheet6['Baths'], errors='coerce')
    sheet6['sqft'] = pd.to_numeric(sheet6['Sqft'].astype(str).str.replace(',', ''), errors='coerce')
    sheet6['source'] = 'Sheet6'
    sheet6['address'] = sheet6['Address']
    sheet6['notes'] = sheet6['Notes'].fillna('') if 'Notes' in sheet6.columns else ''
    sheet6['strategy'] = ''
    sheet6['status'] = ''

    # Normalize to common schema
    cols = ['address', 'city', 'price', 'beds', 'baths', 'sqft', 'notes', 'strategy', 'status', 'source']
    combined = pd.concat([top[cols], sheet5[cols], sheet1[cols], sheet6[cols]], ignore_index=True)
    combined = combined.drop_duplicates(subset=['address'], keep='first')

    # Generate property_id and extract zip
    combined['property_id'] = combined.apply(lambda r: make_property_id(r['address'], r['source']), axis=1)
    combined['zip'] = combined['address'].apply(extract_zip)

    # Placeholder enrichment fields
    for col in ['county', 'metro', 'neighborhood', 'event_date']:
        combined[col] = None

    # Save to processed data folder
    pipeline_cols = ['property_id', 'address', 'zip', 'city', 'county', 'metro', 'neighborhood',
                     'event_date', 'notes', 'price', 'beds', 'baths', 'sqft', 'status', 'strategy', 'source']
    combined[pipeline_cols].to_csv(config.COMBINED_PROPERTIES_CSV, index=False)
    print(f'\nSaved {len(combined)} properties to {config.COMBINED_PROPERTIES_CSV}')

if __name__ == '__main__':
    run()
