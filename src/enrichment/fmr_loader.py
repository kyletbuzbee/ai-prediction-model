#!/usr/bin/env python3
"""
HUD Fair Market Rent (FMR) Data Loader
Loads Texas FMR data 2022-2026 for rent validation and trend analysis.

FMR = 40th percentile rent - whatHUD considers "fair" for Section 8
This is useful for validating our rent predictions against government data.
"""

import pandas as pd
import os
import re
from typing import Dict, Optional, Any, List
from pathlib import Path


class FMRLoader:
    """
    Loads and provides access to HUD Fair Market Rent data for Texas.
    """
    
    def __init__(self, data_dir: str = "."):
        self.data_dir = data_dir
        self.data_by_year = {}
        self.county_lookup = {}
        self.metro_lookup = {}
        self._load_all_years()
    
    def _clean_currency(self, value: Any) -> Optional[float]:
        """Convert currency string like '$1,234' to float 1234.0"""
        if pd.isna(value) or value is None:
            return None
        if isinstance(value, (int, float)):
            return float(value)
        # Remove $ and commas
        cleaned = str(value).replace('$', '').replace(',', '').strip()
        try:
            return float(cleaned)
        except ValueError:
            return None
    
    def _load_year(self, year: int) -> pd.DataFrame:
        """Load FMR data for a specific year."""
        filename = f"FMR 2025-texas - {year}.csv"
        filepath = os.path.join(self.data_dir, filename)
        
        if not os.path.exists(filepath):
            print(f"Warning: {filepath} not found")
            return pd.DataFrame()
        
        # Read CSV - the files have two sections (metro and local)
        # We need to find where each section starts
        df = pd.read_csv(filepath, header=0)
        
        return df
    
    def _load_all_years(self) -> None:
        """Load all available FMR years."""
        available_years = [2022, 2023, 2024, 2025, 2026]
        
        for year in available_years:
            df = self._load_year(year)
            if not df.empty:
                self.data_by_year[year] = df
                print(f"Loaded FMR {year}: {len(df)} rows")
        
        # Build lookup tables
        self._build_lookups()
    
    def _build_lookups(self) -> None:
        """Build county and metro lookup tables from all years."""
        # Use the most recent year (2026) for primary lookups
        if 2026 in self.data_by_year:
            df = self.data_by_year[2026]
            
            # Process Metropolitan Area Summary (first section)
            metro_rows = df.iloc[:50]  # First ~50 rows are metro areas
            for _, row in metro_rows.iterrows():
                metro_name = row.iloc[0]  # First column is metro name
                if pd.notna(metro_name) and 'MSA' in str(metro_name) or 'HUD Metro' in str(metro_name):
                    self.metro_lookup[str(metro_name).strip()] = {
                        'efficiency': self._clean_currency(row.iloc[1]),
                        'one_bedroom': self._clean_currency(row.iloc[2]),
                        'two_bedroom': self._clean_currency(row.iloc[3]),
                        'three_bedroom': self._clean_currency(row.iloc[4]),
                        'four_bedroom': self._clean_currency(row.iloc[5]),
                    }
            
            # Process Local Area Summary (second section)  
            # Locality rows start around row 50
            local_rows = df.iloc[50:]
            for _, row in local_rows.iterrows():
                locality = row.iloc[0]  # Locality Name
                if pd.notna(locality) and 'County' in str(locality):
                    county_name = str(locality).replace(' County', '').strip()
                    self.county_lookup[county_name.lower()] = {
                        'locality': locality,
                        'metro_area': row.iloc[1] if len(row) > 1 else None,
                        'efficiency': self._clean_currency(row.iloc[2]) if len(row) > 2 else None,
                        'one_bedroom': self._clean_currency(row.iloc[3]) if len(row) > 3 else None,
                        'two_bedroom': self._clean_currency(row.iloc[4]) if len(row) > 4 else None,
                        'three_bedroom': self._clean_currency(row.iloc[5]) if len(row) > 5 else None,
                        'four_bedroom': self._clean_currency(row.iloc[6]) if len(row) > 6 else None,
                    }
    
    def get_fmr_by_county(self, county_name: str, bedrooms: int = 2) -> Optional[float]:
        """
        Get FMR for a county.
        
        Args:
            county_name: County name (e.g., "Smith", "Smith County")
            bedrooms: Number of bedrooms (1-4)
            
        Returns:
            FMR rent value or None if not found
        """
        # Clean county name
        county_clean = county_name.replace(' County', '').strip().lower()
        
        if county_clean not in self.county_lookup:
            return None
        
        bedroom_map = {
            0: 'efficiency',
            1: 'one_bedroom', 
            2: 'two_bedroom',
            3: 'three_bedroom',
            4: 'four_bedroom'
        }
        
        col = bedroom_map.get(bedrooms, 'two_bedroom')
        return self.county_lookup[county_clean].get(col)
    
    def get_fmr_by_metro(self, metro_name: str, bedrooms: int = 2) -> Optional[float]:
        """
        Get FMR for a metro area.
        
        Args:
            metro_name: Metro area name (e.g., "Tyler, TX MSA")
            bedrooms: Number of bedrooms (1-4)
            
        Returns:
            FMR rent value or None if not found
        """
        # Try exact match first
        if metro_name in self.metro_lookup:
            bedroom_map = {
                0: 'efficiency',
                1: 'one_bedroom',
                2: 'two_bedroom',
                3: 'three_bedroom',
                4: 'four_bedroom'
            }
            col = bedroom_map.get(bedrooms, 'two_bedroom')
            return self.metro_lookup[metro_name].get(col)
        
        # Try partial match
        for metro_key in self.metro_lookup:
            if metro_name.lower() in metro_key.lower() or metro_key.lower() in metro_name.lower():
                bedroom_map = {
                    0: 'efficiency',
                    1: 'one_bedroom',
                    2: 'two_bedroom',
                    3: 'three_bedroom',
                    4: 'four_bedroom'
                }
                col = bedroom_map.get(bedrooms, 'two_bedroom')
                return self.metro_lookup[metro_key].get(col)
        
        return None
    
    def get_fmr_for_property(self, city: str, county: str = None, 
                            state: str = 'TX', bedrooms: int = 2) -> Optional[float]:
        """
        Get FMR for a property based on city or county.
        
        Args:
            city: City name
            county: County name (optional)
            state: State (default TX)
            bedrooms: Number of bedrooms
            
        Returns:
            FMR rent value or None
        """
        # First try county
        if county:
            fmr = self.get_fmr_by_county(county, bedrooms)
            if fmr:
                return fmr
        
        # Then try to infer from city
        # Map cities to their metro/county
        city_to_county = {
            'tyler': 'Smith',
            'longview': 'Gregg',
            'houston': 'Harris',
            'dallas': 'Dallas',
            'austin': 'Travis',
            'san antonio': 'Bexar',
            'fort worth': 'Tarrant',
            'waco': 'McLennan',
            'midland': 'Midland',
            'odessa': 'Ector',
            'lubbock': 'Lubbock',
            'amarillo': 'Potter',
            'beaumont': 'Jefferson',
            'corpus christi': 'Nueces',
            'laredo': 'Webb',
            'brownsville': 'Cameron',
            'mcallen': 'Hidalgo',
            'el paso': 'El Paso',
            'killeen': 'Bell',
            'temple': 'Bell',
            'wichita falls': 'Wichita',
            'sherman': 'Grayson',
            'denison': 'Grayson',
            'texarkana': 'Bowie',
            'victoria': 'Victoria',
            'san angelo': 'Tom Green',
            'abilene': 'Taylor',
            'college station': 'Brazos',
            'bryan': 'Brazos',
        }
        
        city_lower = city.lower().strip() if city else ''
        if city_lower in city_to_county:
            return self.get_fmr_by_county(city_to_county[city_lower], bedrooms)
        
        return None
    
    def validate_rent(self, predicted_rent: float, county: str = None,
                    city: str = None, bedrooms: int = 2) -> Dict[str, Any]:
        """
        Validate a predicted rent against FMR data.
        
        Args:
            predicted_rent: Our predicted rent
            county: County name
            city: City name
            bedrooms: Number of bedrooms
            
        Returns:
            Dict with validation results
        """
        fmr = self.get_fmr_for_property(city, county, bedrooms=bedrooms)
        
        if not fmr:
            return {
                'validated': False,
                'fmr_found': False,
                'message': 'FMR data not available for this location'
            }
        
        # FMR is 40th percentile - our rents should typically be at or above this
        # But not TOO far above (might indicate overestimation)
        ratio = predicted_rent / fmr if fmr > 0 else 0
        
        if ratio < 0.8:
            status = 'LOW - Below 80% of FMR'
            is_valid = False
        elif ratio < 1.0:
            status = 'OK - Below FMR (potential bargain)'
            is_valid = True
        elif ratio < 1.3:
            status = 'OK - At or above FMR (market rate)'
            is_valid = True
        elif ratio < 1.5:
            status = 'HIGH - Above 130% of FMR (verify)'
            is_valid = True  # Could be valid for nice properties
        else:
            status = 'SUSPICIOUS - Above 150% of FMR'
            is_valid = False
        
        return {
            'validated': True,
            'fmr_found': True,
            'predicted_rent': predicted_rent,
            'fmr': fmr,
            'ratio': ratio,
            'status': status,
            'is_valid': is_valid,
            'message': f'Predicted rent is {ratio:.1%} of FMR'
        }
    
    def get_rent_trend(self, county: str, bedrooms: int = 2) -> Optional[Dict[str, float]]:
        """
        Get rent trend for a county over available years.
        
        Args:
            county: County name
            bedrooms: Number of bedrooms
            
        Returns:
            Dict mapping year to FMR value
        """
        county_clean = county.replace(' County', '').strip().lower()
        trend = {}
        
        for year, df in sorted(self.data_by_year.items()):
            # Search for this county in the local section
            local_rows = df.iloc[50:]  # Approximate local section
            for _, row in local_rows.iterrows():
                locality = row.iloc[0]
                if pd.notna(locality) and county_clean in str(locality).lower():
                    col_idx = bedrooms + 2  # efficiency is col 2, 1br is col 3, etc.
                    if len(row) > col_idx:
                        fmr_val = self._clean_currency(row.iloc[col_idx])
                        if fmr_val:
                            trend[year] = fmr_val
                    break
        
        return trend if trend else None
    
    def get_all_counties(self) -> List[str]:
        """Get list of all Texas counties in FMR data."""
        return sorted(self.county_lookup.keys())
    
    def get_all_metros(self) -> List[str]:
        """Get list of all Texas metro areas in FMR data."""
        return sorted(self.metro_lookup.keys())


# ============================================================
# STANDALONE TEST
# ============================================================

if __name__ == "__main__":
    fmr = FMRLoader()
    
    print("=== FMR Loader Test ===\n")
    
    # Test county lookups
    print("County FMR Tests (2-bedroom):")
    for county in ['Smith', 'Gregg', 'Harris', 'Dallas', 'Travis']:
        fmr_val = fmr.get_fmr_by_county(county, bedrooms=2)
        print(f"  {county} County: ${fmr_val:,.0f}" if fmr_val else f"  {county} County: N/A")
    
    print("\nMetro FMR Tests (2-bedroom):")
    for metro in ['Tyler, TX MSA', 'Longview, TX HUD Metro FMR Area', 'Dallas, TX HUD Metro FMR Area']:
        fmr_val = fmr.get_fmr_by_metro(metro, bedrooms=2)
        print(f"  {metro}: ${fmr_val:,.0f}" if fmr_val else f"  {metro}: N/A")
    
    # Test rent validation
    print("\n=== Rent Validation Tests ===")
    test_cases = [
        (1300, 'Tyler', 'Smith'),
        (1100, 'Longview', 'Gregg'),
        (2000, 'Houston', 'Harris'),
        (800, 'Tyler', 'Smith'),  # Too low
        (2500, 'Tyler', 'Smith'),  # Suspiciously high
    ]
    
    for rent, city, county in test_cases:
        result = fmr.validate_rent(rent, county=county, city=city, bedrooms=2)
        print(f"\nPredicted: ${rent:,}, City: {city}, County: {county}")
        print(f"  Status: {result['status']}")
        print(f"  Message: {result['message']}")
    
    # Test rent trends
    print("\n=== Rent Trends (Smith County - 2BR) ===")
    trend = fmr.get_rent_trend('Smith', bedrooms=2)
    if trend:
        for year, rent in sorted(trend.items()):
            change = ""
            if year > min(trend.keys()):
                prev = trend[year - 1]
                pct_change = ((rent - prev) / prev) * 100
                change = f" ({pct_change:+.1f}%)"
            print(f"  {year}: ${rent:,.0f}{change}")
    
    # List some counties
    print(f"\n=== Counties Available: {len(fmr.get_all_counties())} ===")
    print(f"Sample: {fmr.get_all_counties()[:10]}")