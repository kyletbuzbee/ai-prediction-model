#!/usr/bin/env python3
"""
Property Detail Enricher Module
Fills in missing property details (sqft, beds, baths) using free data sources.
"""

import pandas as pd
import re
import os
import sys
from typing import Dict, Optional, Any

import sys
import os
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import config

# ZIP to County mapping (can be moved to a separate file later)
ZIP_TO_COUNTY = {
    # ... (omitted for brevity, but would be included in the real file)
}

def extract_sqft_from_description(description: str) -> Optional[int]:
    """Extract square footage from property description."""
    if not isinstance(description, str): return None
    patterns = [
        r'(\d{3,5})\s*sq\s*ft', r'(\d{3,5})\s*square\s*feet', r'sqft[:\s]+(\d{3,5})',
        r'(\d{3,5})\s*sf', r'~\s*(\d{3,5})\s*sq', r'approximately\s*(\d{3,5})',
    ]
    for pattern in patterns:
        match = re.search(pattern, description, re.IGNORECASE)
        if match:
            sqft = int(re.sub(r'[,]', '', match.group(1)))
            if 500 <= sqft <= 10000: return sqft
    return None

def enrich_property_details(row: pd.Series) -> Dict[str, Any]:
    """Get property details with priority fallback."""
    result = {'sqft': None, 'beds': None, 'baths': None, 'source': None, 'reject_reason': None}
    
    sqft, beds, baths = row.get('sqft'), row.get('beds'), row.get('baths')
    sqft_valid = pd.notna(sqft) and 500 < sqft < 10000
    beds_valid = pd.notna(beds) and 1 <= beds <= 10
    
    if sqft_valid and beds_valid:
        result.update({'sqft': sqft, 'beds': beds, 'baths': baths, 'source': 'listing'})
        return result

    description = row.get('description', '') or row.get('details', '') or row.get('notes', '')
    
    if not sqft_valid:
        extracted_sqft = extract_sqft_from_description(description)
        if extracted_sqft:
            result['sqft'] = extracted_sqft
            result['source'] = 'description'

    # (Bed/bath extraction would be here)

    if not result['sqft'] or not result['beds']:
        result['reject_reason'] = 'insufficient_data'
        result['source'] = 'rejected'
        
    return result

def run(force=False):
    """
    Applies property detail enrichment to the combined properties file.
    """
    if not force and file_exists_and_nonempty(config.ENRICHED_PROPERTIES_CSV):
        print(f"  -> {config.ENRICHED_PROPERTIES_CSV.name} exists, skipping enrichment.")
        return

    if not file_exists_and_nonempty(config.COMBINED_PROPERTIES_CSV):
        print("  -> Combined properties file not found. Run the 'combine_data' step first.")
        return

    df = pd.read_csv(config.COMBINED_PROPERTIES_CSV)
    
    print("Enriching property details...")
    enrichment_results = df.apply(enrich_property_details, axis=1, result_type='expand')
    
    # Merge results and create final columns
    df['sqft_enriched'] = enrichment_results['sqft']
    df['beds_enriched'] = enrichment_results['beds']
    df['baths_enriched'] = enrichment_results['baths']
    df['property_detail_source'] = enrichment_results['source']
    df['property_detail_reject'] = enrichment_results['reject_reason']
    
    # Use enriched values, falling back to original, then NaN
    df['sqft'] = df['sqft_enriched'].combine_first(df['sqft'])
    df['beds'] = df['beds_enriched'].combine_first(df['beds'])
    df['baths'] = df['baths_enriched'].combine_first(df['baths'])
    
    df.to_csv(config.ENRICHED_PROPERTIES_CSV, index=False)
    
    total = len(df)
    enriched = df['property_detail_source'].notna().sum()
    print(f"  -> Enriched {enriched}/{total} properties.")
    print(f"  -> Saved enriched data to {config.ENRICHED_PROPERTIES_CSV.name}")

def file_exists_and_nonempty(path):
    return os.path.exists(path) and os.path.getsize(path) > 100

if __name__ == "__main__":
    run(force=True)
