#!/usr/bin/env python3
"""
scan_and_extract_east_texas.py

Merges Zillow ZIP files, normalizes region names, prefers neighborhood->zip->city->county->metro->national,
and writes enriched CSV + JSONL provenance.

Usage:
  python .\scan_and_extract_east_texas.py --scan_dir "D:\Properties4Creation\BRRR" --properties ".\properties.csv" --out ".\enriched_east_tx.csv" --out_meta ".\enriched_east_tx_meta.jsonl"
"""

import os
import re
import json
import argparse
from glob import iglob, glob
from datetime import datetime
import pandas as pd
import numpy as np
from tqdm import tqdm
import pickle

# -------------------------
# Regex and helpers
# -------------------------
NEIGHBORHOOD_RE = re.compile(r'neighborhood', re.IGNORECASE)
ZIP_RE = re.compile(r'\bzip\b|\bzcta\b', re.IGNORECASE)
CITY_RE = re.compile(r'\bcity\b', re.IGNORECASE)
COUNTY_RE = re.compile(r'\bcounty\b', re.IGNORECASE)
METRO_RE = re.compile(r'\bmetro\b', re.IGNORECASE)
NATIONAL_RE = re.compile(r'national|usa|united', re.IGNORECASE)
MORTGAGE_RE = re.compile(r'mortgage', re.IGNORECASE)
ZHVI_RE = re.compile(r'zhvi|zhvf|zori|zorf', re.IGNORECASE)

CACHE_DIR = ".zillow_cache"
os.makedirs(CACHE_DIR, exist_ok=True)

def normalize_text(s):
    if pd.isna(s):
        return ""
    s = str(s).upper().strip()
    s = re.sub(r'[^A-Z0-9\s]', ' ', s)
    s = re.sub(r'\s+', ' ', s)
    return s

def load_zillow_ts(path):
    try:
        df = pd.read_csv(path, dtype=str)
    except Exception as e:
        print(f"[WARN] Failed to read {path}: {e}")
        return None
    date_cols = [c for c in df.columns if re.match(r'^\d{4}-\d{2}$', c)]
    if not date_cols:
        date_cols = [c for c in df.columns if re.search(r'\d{4}', c)]
    if not date_cols:
        return None
    id_cols = [c for c in ['RegionID','RegionName','RegionType','regionid','regionname','regiontype'] if c in df.columns]
    if not id_cols:
        id_cols = list(df.columns[:3])
    ts = df.melt(id_vars=id_cols, value_vars=date_cols, var_name='date', value_name='value')
    ts = ts.dropna(subset=['value'])
    ts['value'] = pd.to_numeric(ts['value'], errors='coerce')
    ts['date'] = pd.to_datetime(ts['date'], errors='coerce')
    # normalize column names
    colmap = {}
    if 'regionid' not in ts.columns and any(c.lower() == 'regionid' for c in id_cols):
        for c in id_cols:
            if c.lower() == 'regionid':
                colmap[c] = 'regionid'
    if 'regionname' not in ts.columns and any(c.lower() == 'regionname' for c in id_cols):
        for c in id_cols:
            if c.lower() == 'regionname':
                colmap[c] = 'regionname'
    ts = ts.rename(columns=colmap)
    if 'regionname' not in ts.columns:
        if 'regionid' in ts.columns:
            ts['regionname'] = ts['regionid'].astype(str)
        else:
            return None  # Not a Zillow ZIP-format file, skip it
    if 'regionid' not in ts.columns:
        ts['regionid'] = ts['regionname']
    ts['regionname_norm'] = ts['regionname'].astype(str).apply(normalize_text)
    return ts[['regionid','regionname','regionname_norm','date','value']]

def latest_and_changes(series, as_of_date=None):
    if series is None or series.dropna().empty:
        return {'latest': None, 'pct_3m': None, 'pct_12m': None, 'vol_12m': None}
    s = series.sort_index()
    latest = s.iloc[-1]
    if as_of_date is None:
        as_of_date = s.index[-1]
    def pct_change(months):
        try:
            past_date = as_of_date - pd.DateOffset(months=months)
            past = s[:as_of_date].asfreq('M').ffill().loc[:past_date]
            if past.empty: return None
            past_val = past.iloc[-1]
            return (latest - past_val) / past_val if past_val and past_val != 0 else None
        except Exception:
            return None
    pct_3m = pct_change(3)
    pct_12m = pct_change(12)
    try:
        returns = s.pct_change().dropna()
        last_12m = returns.last('365D')
        vol = float(last_12m.std()) if not last_12m.empty else None
    except Exception:
        vol = None
    return {'latest': float(latest) if pd.notna(latest) else None, 'pct_3m': pct_3m, 'pct_12m': pct_12m, 'vol_12m': vol}

# -------------------------
# Catalog and merge ZIP files with caching
# -------------------------
def catalog_files(scan_dir):
    catalog = {'neighborhood': [], 'zip': [], 'city': [], 'county': [], 'metro': [], 'national': [], 'mortgage': [], 'zhvi': [], 'median': [], 'sales': [], 'inventory': [], 'zori': []}
    for path in iglob(os.path.join(scan_dir, '**', '*.csv'), recursive=True):
        if path.lower().endswith('.crdownload'):
            continue
        name = os.path.basename(path)
        lname = name.lower()
        # Handle ZORI (rent) files first - they contain 'zori'
        if 'zori' in lname:
            if 'zip' in lname or 'zcta' in lname:
                catalog['zip'].append(path)
            elif 'city' in lname:
                catalog['city'].append(path)
            elif 'county' in lname:
                catalog['county'].append(path)
            else:
                catalog['zori'].append(path)
        elif NEIGHBORHOOD_RE.search(name):
            catalog['neighborhood'].append(path)
        elif ZIP_RE.search(name):
            catalog['zip'].append(path)
        elif CITY_RE.search(name):
            catalog['city'].append(path)
        elif COUNTY_RE.search(name):
            catalog['county'].append(path)
        elif METRO_RE.search(name):
            catalog['metro'].append(path)
        elif NATIONAL_RE.search(name):
            catalog['national'].append(path)
        elif MORTGAGE_RE.search(name):
            catalog['mortgage'].append(path)
        elif 'median' in lname:
            catalog['median'].append(path)
        elif 'sale' in lname and 'count' in lname:
            catalog['sales'].append(path)
        elif 'inventory' in lname:
            catalog['inventory'].append(path)
        elif ZHVI_RE.search(name):
            catalog['zhvi'].append(path)
        else:
            catalog['zip'].append(path)
    return catalog

def merge_zip_files(zip_paths):
    cache_file = os.path.join(CACHE_DIR, 'zillow_zip_merged.pkl')
    # if cache exists and newer than files, use it
    if os.path.exists(cache_file):
        try:
            with open(cache_file, 'rb') as fh:
                cached = pickle.load(fh)
            # quick freshness check: if any source file is newer than cache, rebuild
            cache_mtime = os.path.getmtime(cache_file)
            rebuild = any(os.path.getmtime(p) > cache_mtime for p in zip_paths if os.path.exists(p))
            if not rebuild:
                return cached
        except Exception:
            pass
    dfs = []
    for f in zip_paths:
        ts = load_zillow_ts(f)
        if ts is None:
            continue
        ts['__source_file'] = os.path.basename(f)
        dfs.append(ts)
    if not dfs:
        merged = None
    else:
        merged = pd.concat(dfs, ignore_index=True)
        # normalize regionname_norm
        merged['regionname_norm'] = merged['regionname_norm'].astype(str).apply(normalize_text)
    with open(cache_file, 'wb') as fh:
        pickle.dump(merged, fh)
    return merged

# -------------------------
# Query helpers
# -------------------------
def query_by_zip(merged_zip_df, zip_code):
    if merged_zip_df is None or zip_code is None:
        return None
    z = str(zip_code).zfill(5)
    # exact regionid match
    match = merged_zip_df[merged_zip_df['regionid'].astype(str).str.contains(r'\b' + re.escape(z) + r'\b', na=False)]
    # exact regionname numeric match
    if match.empty:
        match = merged_zip_df[merged_zip_df['regionname'].astype(str).str.contains(r'\b' + re.escape(z) + r'\b', na=False)]
    # substring fallback (e.g., "ZCTA 75760" or "ZIP 75760")
    if match.empty:
        match = merged_zip_df[merged_zip_df['regionname'].astype(str).str.contains(z, na=False)]
    if match.empty:
        return None
    s = match.groupby('date')['value'].mean().sort_index()
    s.index = pd.to_datetime(s.index)
    return s

def query_by_city(ts_df, city_name):
    """Query time series data by city name with exact matching"""
    if ts_df is None or not city_name:
        return None
    city_upper = str(city_name).upper().strip()
    # Exact match on RegionName
    if 'RegionName' in ts_df.columns:
        matches = ts_df[ts_df['RegionName'].str.upper() == city_upper]
        if not matches.empty:
            s = matches.groupby('date')['value'].mean().sort_index()
            s.index = pd.to_datetime(s.index)
            return s
    return None

def query_by_text(ts_df, text):
    if ts_df is None or not text:
        return None
    key = normalize_text(text)
    match = ts_df[ts_df['regionname_norm'].str.contains(key, na=False)]
    if match.empty:
        return None
    s = match.groupby('date')['value'].mean().sort_index()
    s.index = pd.to_datetime(s.index)
    return s

# -------------------------
# Main enrichment
# -------------------------
def enrich_from_folder(scan_dir, properties_csv, out_csv, out_meta, sales_threshold=5):
    catalog = catalog_files(scan_dir)
    print("[INFO] Cataloged files:", {k: len(v) for k,v in catalog.items()})

    # merge zip files
    merged_zip = merge_zip_files(catalog.get('zip', []))
    # load other single-file series (first available)
    def load_first(paths):
        return load_zillow_ts(paths[0]) if paths else None

    ts_neighborhood = load_first(catalog.get('neighborhood', []))
    ts_city = load_first(catalog.get('city', []))
    ts_county = load_first(catalog.get('county', []))
    ts_metro = load_first(catalog.get('metro', []))
    ts_national = load_first(catalog.get('national', []))
    ts_mortgage = load_first(catalog.get('mortgage', []))
    ts_zhvi = load_first(catalog.get('zhvi', []))
    ts_median = load_first(catalog.get('median', []))
    ts_sales = load_first(catalog.get('sales', []))
    ts_inventory = load_first(catalog.get('inventory', []))
    
    # Load ZHVI data (home values) separately from rent data
    # ZHVI files contain home values, ZORI files contain rent
    ts_zhvi_zip = None
    ts_zhvi_city = None
    ts_zhvi_county = None
    
    # Get ZHVI-specific files (not ZORI)
    zhvi_zip_paths = [p for p in catalog.get('zip', []) if 'zhvi' in p.lower() and 'zori' not in p.lower()]
    if zhvi_zip_paths:
        ts_zhvi_zip = load_zillow_ts(zhvi_zip_paths[0])
    zhvi_city_paths = [p for p in catalog.get('city', []) if 'zhvi' in p.lower() and 'zori' not in p.lower()]
    if zhvi_city_paths:
        ts_zhvi_city = load_zillow_ts(zhvi_city_paths[0])
    zhvi_county_paths = [p for p in catalog.get('county', []) if 'zhvi' in p.lower() and 'zori' not in p.lower()]
    if zhvi_county_paths:
        ts_zhvi_county = load_zillow_ts(zhvi_county_paths[0])
    
    # Load rent data (ZORI) - explicit loading
    ts_rent_zip = None
    ts_rent_city = None
    rent_zip_paths = [p for p in catalog.get('zip', []) if 'zori' in p.lower()]
    if rent_zip_paths:
        ts_rent_zip = load_zillow_ts(rent_zip_paths[0])
    rent_city_paths = [p for p in catalog.get('city', []) if 'zori' in p.lower()]
    if rent_city_paths:
        ts_rent_city = load_zillow_ts(rent_city_paths[0])

    print("[INFO] Loaded series presence:",
          "zip_merged", bool(merged_zip is not None and not merged_zip.empty),
          "zhvi_zip", bool(ts_zhvi_zip is not None and not ts_zhvi_zip.empty),
          "zhvi_city", bool(ts_zhvi_city is not None and not ts_zhvi_city.empty),
          "neighborhood", bool(ts_neighborhood is not None and not ts_neighborhood.empty),
          "county", bool(ts_county is not None and not ts_county.empty),
          "metro", bool(ts_metro is not None and not ts_metro.empty),
          "mortgage", bool(ts_mortgage is not None and not ts_mortgage.empty),
          "rent_zip", bool(ts_rent_zip is not None and not ts_rent_zip.empty),
          "rent_city", bool(ts_rent_city is not None and not ts_rent_city.empty))

    props = pd.read_csv(properties_csv, dtype=str)
    if 'property_id' not in props.columns:
        raise SystemExit("properties CSV must include 'property_id' column")
    for c in ['address','zip','city','county','metro','neighborhood','event_date']:
        if c not in props.columns:
            props[c] = None
    props['zip'] = props['zip'].astype(str).str.replace(r'\.0$', '', regex=True).str.zfill(5).replace('nan', None)
    props['city_norm'] = props['city'].astype(str).apply(normalize_text)
    props['county_norm'] = props['county'].astype(str).apply(normalize_text)
    props['neighborhood_norm'] = props['neighborhood'].astype(str).apply(normalize_text)
    props['event_date'] = pd.to_datetime(props['event_date'], errors='coerce')

    enriched = []
    meta = []

    for _, r in tqdm(props.iterrows(), total=len(props)):
        pid = r['property_id']
        as_of = r['event_date'] if pd.notna(r['event_date']) else None

        out = {'property_id': pid, 'address': r.get('address'), 'zip': r.get('zip'), 'city': r.get('city'),
               'county': r.get('county'), 'metro': r.get('metro'), 'neighborhood': r.get('neighborhood'),
               'event_date': str(as_of.date()) if as_of is not None else None}
        provenance = {}
        notes = []

        # 1) ZIP-level ZHVI (home values)
        zhvi_series = None
        used_level = None
        if ts_zhvi_zip is not None and not ts_zhvi_zip.empty and r.get('zip'):
            s = query_by_zip(ts_zhvi_zip, r.get('zip'))
            if s is not None and not s.dropna().empty:
                zhvi_series = s
                used_level = 'zip_zhvi'
        # 2) city-level ZHVI (home values) - use dedicated ZHVI city file
        if zhvi_series is None and ts_zhvi_city is not None and not ts_zhvi_city.empty and r.get('city'):
            s = query_by_city(ts_zhvi_city, r.get('city'))
            if s is not None and not s.dropna().empty:
                zhvi_series = s
                used_level = 'city_zhvi'
        # 3) neighborhood
        if zhvi_series is None and ts_neighborhood is not None and not ts_neighborhood.empty and r.get('neighborhood'):
            s = query_by_text(ts_neighborhood, r.get('neighborhood'))
            if s is not None and not s.dropna().empty:
                zhvi_series = s
                used_level = 'neighborhood'
        # 4) city fallback (if city ZHVI not available, try text match on zhvi city)
        if zhvi_series is None and ts_zhvi_city is not None and not ts_zhvi_city.empty and r.get('city'):
            s = query_by_text(ts_zhvi_city, r.get('city'))
            if s is not None and not s.dropna().empty:
                zhvi_series = s
                used_level = 'city_zhvi_text'
        # 5) county ZHVI
        if zhvi_series is None and ts_zhvi_county is not None and not ts_zhvi_county.empty and r.get('county'):
            s = query_by_text(ts_zhvi_county, r.get('county'))
            if s is not None and not s.dropna().empty:
                zhvi_series = s
                used_level = 'county_zhvi'
        # 6) metro
        if zhvi_series is None and ts_metro is not None and not ts_metro.empty:
            s = ts_metro.groupby('date')['value'].mean()
            zhvi_series = s
            used_level = 'metro'
            notes.append('Used metro fallback')
        # 7) aggregate zhvi
        if zhvi_series is None and ts_zhvi is not None and not ts_zhvi.empty:
            zhvi_series = ts_zhvi.groupby('date')['value'].mean()
            used_level = 'zhvi_aggregate'
            notes.append('Used aggregate ZHVI fallback')

        if zhvi_series is not None:
            stats = latest_and_changes(zhvi_series, as_of_date=as_of)
            out.update({'zhvi_latest': stats['latest'], 'zhvi_3mo_pct': stats['pct_3m'], 'zhvi_12mo_pct': stats['pct_12m'], 'zhvi_volatility': stats['vol_12m']})
            provenance['zhvi'] = {'level': used_level, 'file': None}
            # attach file name if available
            if used_level == 'zip_zhvi' and zhvi_zip_paths:
                provenance['zhvi']['file'] = os.path.basename(zhvi_zip_paths[0])
            elif used_level == 'city_zhvi' and zhvi_city_paths:
                provenance['zhvi']['file'] = os.path.basename(zhvi_city_paths[0])
            elif used_level == 'county_zhvi' and zhvi_county_paths:
                provenance['zhvi']['file'] = os.path.basename(zhvi_county_paths[0])
            elif used_level and catalog.get(used_level):
                provenance['zhvi']['file'] = os.path.basename(catalog[used_level][0])
        else:
            out.update({'zhvi_latest': None, 'zhvi_3mo_pct': None, 'zhvi_12mo_pct': None, 'zhvi_volatility': None})
            provenance['zhvi'] = {'level': None, 'file': None}

        # Rent: try ZIP ZORI -> city ZORI -> county ZORI
        rent_series = None
        rent_level = None
        # Try ZIP-level ZORI first
        if ts_rent_zip is not None and not ts_rent_zip.empty and r.get('zip'):
            s = query_by_zip(ts_rent_zip, r.get('zip'))
            if s is not None and not s.dropna().empty:
                rent_series = s
                rent_level = 'zip_zori'
        # Try city-level ZORI
        if rent_series is None and ts_rent_city is not None and not ts_rent_city.empty and r.get('city'):
            s = query_by_city(ts_rent_city, r.get('city'))
            if s is not None and not s.dropna().empty:
                rent_series = s
                rent_level = 'city_zori'
        # Fallback: estimate rent as 0.8% of ZHVI monthly (will be done in simple.py)
        if rent_series is not None:
            rstats = latest_and_changes(rent_series, as_of_date=as_of)
            out.update({'rent_latest': rstats['latest'], 'rent_3mo_pct': rstats['pct_3m'], 'rent_12mo_pct': rstats['pct_12m']})
            provenance['rent'] = {'level': rent_level, 'file': os.path.basename(rent_zip_paths[0]) if rent_level == 'zip_zori' and rent_zip_paths else os.path.basename(rent_city_paths[0]) if rent_level == 'city_zori' and rent_city_paths else None}
        else:
            out.update({'rent_latest': None, 'rent_3mo_pct': None, 'rent_12mo_pct': None})
            provenance['rent'] = {'level': None, 'file': None}

        # Sales counts and median sale (try merged zip then county)
        sc_series = None
        if merged_zip is not None and not merged_zip.empty and r.get('zip'):
            sc_series = query_by_zip(merged_zip, r.get('zip'))
        if sc_series is None and ts_county is not None and not ts_county.empty and r.get('county'):
            sc_series = query_by_text(ts_county, r.get('county'))
        if sc_series is not None and not sc_series.empty:
            # Calculate sales counts for last 12 months
            try:
                sc_series = sc_series.sort_index()
                # Get last 12 months of data
                cutoff_date = pd.Timestamp('now') - pd.DateOffset(months=12)
                sc_12m = sc_series[sc_series.index >= cutoff_date]
                sc12 = int(sc_12m.sum()) if not sc_12m.empty else None
                # Get last 3 months
                cutoff_3m = pd.Timestamp('now') - pd.DateOffset(months=3)
                sc_3m = sc_series[sc_series.index >= cutoff_3m]
                sc3 = int(sc_3m.sum()) if not sc_3m.empty else None
            except Exception:
                sc12 = sc3 = None
        else:
            sc12 = sc3 = None
        out.update({'sales_count_12mo': sc12, 'sales_count_3mo': sc3})
        provenance['sales_count'] = {'file': None}
        if catalog.get('sales'):
            provenance['sales_count']['file'] = os.path.basename(catalog['sales'][0])

        # Median sale
        med_series = None
        if merged_zip is not None and not merged_zip.empty and r.get('zip'):
            med_series = query_by_zip(merged_zip, r.get('zip'))
        if med_series is None and ts_county is not None and not ts_county.empty and r.get('county'):
            med_series = query_by_text(ts_county, r.get('county'))
        med_latest = latest_and_changes(med_series, as_of_date=as_of)['latest'] if med_series is not None else None
        out['median_sale_12mo'] = med_latest
        provenance['median_sale'] = {'file': None}
        if catalog.get('median'):
            provenance['median_sale']['file'] = os.path.basename(catalog['median'][0])

        # Inventory
        inv_series = None
        if merged_zip is not None and not merged_zip.empty and r.get('zip'):
            inv_series = query_by_zip(merged_zip, r.get('zip'))
        if inv_series is None and ts_county is not None and not ts_county.empty and r.get('county'):
            inv_series = query_by_text(ts_county, r.get('county'))
        inv_latest = latest_and_changes(inv_series, as_of_date=as_of)['latest'] if inv_series is not None else None
        out['inventory_latest'] = inv_latest
        provenance['inventory'] = {'file': None}
        if catalog.get('inventory'):
            provenance['inventory']['file'] = os.path.basename(catalog['inventory'][0])

        # Mortgage
        if ts_mortgage is not None and not ts_mortgage.empty:
            m_series = ts_mortgage.groupby('date')['value'].mean()
            mstats = latest_and_changes(m_series, as_of_date=as_of)
            out['mortgage_payment_latest'] = mstats['latest']
            provenance['mortgage'] = {'file': os.path.basename(catalog['mortgage'][0]) if catalog.get('mortgage') else None}
        else:
            out['mortgage_payment_latest'] = None
            provenance['mortgage'] = {'file': None}

        try:
            out['inventory_ratio'] = (out['inventory_latest'] / out['sales_count_12mo']) if out['inventory_latest'] and out['sales_count_12mo'] else None
        except Exception:
            out['inventory_ratio'] = None

        if out.get('sales_count_12mo') is not None and out['sales_count_12mo'] < sales_threshold:
            notes.append(f"sales_count_12mo < {sales_threshold}; series may be thin")

        used_files = [v.get('file') for v in provenance.values() if v.get('file')]
        out['feature_source_files'] = ';'.join([f for f in used_files if f])

        enriched.append(out)
        meta.append({'property_id': pid, 'provenance': provenance, 'notes': notes, 'generated_at': datetime.utcnow().isoformat() + 'Z'})

    pd.DataFrame(enriched).to_csv(out_csv, index=False)
    with open(out_meta, 'w', encoding='utf-8') as fh:
        for m in meta:
            fh.write(json.dumps(m) + '\n')

    print("[DONE] Wrote:", out_csv, out_meta)

# -------------------------
# CLI
# -------------------------
if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--scan_dir', required=True, help='Folder to scan recursively for Zillow CSVs')
    ap.add_argument('--properties', required=True, help='CSV of properties with columns: property_id,address,zip,city,county,metro,neighborhood,event_date')
    ap.add_argument('--out', default='enriched_east_tx.csv', help='Output CSV path')
    ap.add_argument('--out_meta', default='enriched_east_tx_meta.jsonl', help='Output JSONL metadata path')
    ap.add_argument('--sales_threshold', type=int, default=5, help='If ZIP sales < threshold, flag as thin')
    args = ap.parse_args()
    enrich_from_folder(args.scan_dir, args.properties, args.out, args.out_meta, sales_threshold=args.sales_threshold)
