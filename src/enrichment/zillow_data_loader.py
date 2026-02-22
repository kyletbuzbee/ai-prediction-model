#!/usr/bin/env python3
"""
Zillow Data Loader Module
Integrates all Zillow ZHVI, ZORI, and growth data files for BRRR predictions.

New data files integrated:
- Bedroom count specific ZHVI (3 and 4 bedroom)
- Tier-based ZHVI (affordability tiers: 0.0-0.33, 0.33-0.67)
- ZORI rent index data (city and zip level)
- ZHVF growth forecasts
- Metro-level data

This module replaces hardcoded city-level baselines with actual Zillow market data.
"""

import pandas as pd
import numpy as np
import os
import re
from typing import Dict, Optional, Tuple, Any
from functools import lru_cache

# ============================================================
# FILE PATHS - All new data files
# ============================================================

# ZIP-level ZHVI (Home Value Index) - primary ARV source
ZHVI_ZIP_SFR = "Zip_zhvi_uc_sfr_tier_0.33_0.67_sm_sa_month.csv"
ZHVI_ZIP_SFRCONDO = "Zip_zhvi_uc_sfrcondo_tier_0.33_0.67_sm_sa_month.csv"

# Bedroom-specific ZHVI (more accurate for BRRR analysis)
ZHVI_ZIP_BDR3 = "Zip_zhvi_bdrmcnt_3_uc_sfrcondo_tier_0.33_0.67_sm_sa_month.csv"
ZHVI_ZIP_BDR4 = "Zip_zhvi_bdrmcnt_4_uc_sfrcondo_tier_0.33_0.67_sm_sa_month.csv"

# Neighborhood-level ZHVI (highest granularity)
ZHVI_NEIGHBORHOOD_SFR = "Neighborhood_zhvi_uc_sfr_sm_sa_month.csv"
ZHVI_NEIGHBORHOOD_SFRCONDO = "Neighborhood_zhvi_uc_sfrcondo_tier_0.33_0.67_sm_sa_month.csv"
ZHVI_NEIGHBORHOOD_BDR3 = "Neighborhood_zhvi_bdrmcnt_3_uc_sfrcondo_tier_0.33_0.67_sm_sa_month.csv"
ZHVI_NEIGHBORHOOD_BDR4 = "Neighborhood_zhvi_bdrmcnt_4_uc_sfrcondo_tier_0.33_0.67_sm_sa_month.csv"

# City-level ZHVI
ZHVI_CITY_SFRCONDO_TIER_LOW = "City_zhvi_uc_sfrcondo_tier_0.0_0.33_sm_sa_month.csv"
ZHVI_CITY_SFRCONDO_TIER_MID = "City_zhvi_uc_sfrcondo_tier_0.33_0.67_sm_sa_month.csv"

# ZORI (Rent Index) - primary rent source
ZORI_ZIP_SA = "Zip_zori_uc_sfrcondomfr_sm_sa_month.csv"  # Seasonally adjusted
ZORI_ZIP = "Zip_zori_uc_sfrcondomfr_sm_month.csv"
ZORI_CITY_SA = "City_zori_uc_sfrcondomfr_sm_sa_month.csv"
ZORI_CITY = "City_zori_uc_sfrcondomfr_sm_month.csv"

# Growth forecasts
ZHVF_GROWTH_ZIP = "Zip_zhvf_growth_uc_sfrcondo_tier_0.33_0.67_sm_sa_month.csv"

# Metro-level data
METRO_MEDIAN_SALE = "Metro_median_sale_price_uc_sfrcondo_sm_week.csv"
METRO_MLP = "Metro_mlp_uc_sfrcondo_sm_month.csv"

# County-level ZHVI (fallback)
ZHVI_COUNTY_SFR = "County_zhvi_uc_sfr_tier_0.33_0.67_sm_sa_month.csv"
ZHVI_COUNTY_SFRCONDO = "County_zhvi_uc_sfrcondo_tier_0.0_0.33_sm_sa_month.csv"


class ZillowDataLoader:
    """
    Centralized loader for all Zillow market data.
    Provides lookup functions for ARV, rent, and growth by location.
    """
    
    def __init__(self, data_dir: str = "."):
        self.data_dir = data_dir
        self._zhvi_zip = None
        self._zhvi_zip_bdr3 = None
        self._zhvi_zip_bdr4 = None
        self._zori_zip = None
        self._zori_city = None
        self._growth_zip = None
        self._metro_data = None
        self._zhvi_city = None
        self._zhvi_neighborhood = None
        self._county_zhvi = None
        self._loaded = False
    
    def _get_latest_value(self, row: pd.Series, date_cols: list) -> Optional[float]:
        """Extract the latest (most recent) value from date columns."""
        if date_cols is None or len(date_cols) == 0:
            return None
        # Get the last non-null value from the date columns
        for col in reversed(date_cols):
            if col in row.index and pd.notna(row[col]):
                try:
                    return float(row[col])
                except (ValueError, TypeError):
                    continue
        return None
    
    def _get_date_columns(self, df: pd.DataFrame) -> list:
        """Get list of date column names (YYYY-MM-DD format)."""
        return [c for c in df.columns if re.match(r'\\d{4}-\\d{2}-\\d{2}', str(c))]
    
    def load_all(self) -> None:
        """Load all Zillow data files into memory."""
        print("Loading Zillow data files...")
        
        # Load ZIP-level ZHVI
        self._load_zhvi_zip()
        
        # Load bedroom-specific ZHVI
        self._load_zhvi_zip_bedroom()
        
        # Load ZORI (rent) data
        self._load_zori()
        
        # Load growth forecasts
        self._load_growth()
        
        # Load Metro data
        self._load_metro()
        
        # Load city/neighborhood data
        self._load_city_neighborhood()
        
        # Load county fallback
        self._load_county()
        
        self._loaded = True
        print("Zillow data loaded successfully.")
    
    def _load_zhvi_zip(self) -> None:
        """Load ZIP-level ZHVI data."""
        filepath = os.path.join(self.data_dir, ZHVI_ZIP_SFR)
        if os.path.exists(filepath):
            try:
                self._zhvi_zip = pd.read_csv(filepath, dtype=str)
                date_cols = self._get_date_columns(self._zhvi_zip)
                self._zhvi_zip_date_cols = date_cols
                # Convert RegionName to string (handle both padded and non-padded ZIPs)
                self._zhvi_zip['RegionName'] = self._zhvi_zip['RegionName'].astype(str).str.zfill(5)
                print(f"  Loaded ZHVI ZIP SFR: {len(self._zhvi_zip)} regions")
            except Exception as e:
                print(f"  Warning: Could not load {filepath}: {e}")
                self._zhvi_zip = None
        else:
            print(f"  File not found: {filepath}")
    
    def _load_zhvi_zip_bedroom(self) -> None:
        """Load bedroom-specific ZHVI data."""
        # 3-bedroom
        filepath = os.path.join(self.data_dir, ZHVI_ZIP_BDR3)
        if os.path.exists(filepath):
            try:
                self._zhvi_zip_bdr3 = pd.read_csv(filepath, dtype=str)
                self._zhvi_zip_bdr3['RegionName'] = self._zhvi_zip_bdr3['RegionName'].astype(str).str.zfill(5)
                print(f"  Loaded ZHVI ZIP BDR3: {len(self._zhvi_zip_bdr3)} regions")
            except Exception as e:
                print(f"  Warning: Could not load {filepath}: {e}")
                self._zhvi_zip_bdr3 = None
        
        # 4-bedroom
        filepath = os.path.join(self.data_dir, ZHVI_ZIP_BDR4)
        if os.path.exists(filepath):
            try:
                self._zhvi_zip_bdr4 = pd.read_csv(filepath, dtype=str)
                self._zhvi_zip_bdr4['RegionName'] = self._zhvi_zip_bdr4['RegionName'].astype(str).str.zfill(5)
                print(f"  Loaded ZHVI ZIP BDR4: {len(self._zhvi_zip_bdr4)} regions")
            except Exception as e:
                print(f"  Warning: Could not load {filepath}: {e}")
                self._zhvi_zip_bdr4 = None
    
    def _load_zori(self) -> None:
        """Load ZORI (rent index) data."""
        # ZIP-level seasonally adjusted
        filepath = os.path.join(self.data_dir, ZORI_ZIP_SA)
        if os.path.exists(filepath):
            try:
                self._zori_zip = pd.read_csv(filepath, dtype=str)
                self._zori_zip['RegionName'] = self._zori_zip['RegionName'].astype(str).str.zfill(5)
                print(f"  Loaded ZORI ZIP: {len(self._zori_zip)} regions")
            except Exception as e:
                print(f"  Warning: Could not load {filepath}: {e}")
                self._zori_zip = None
        
        # City-level
        filepath = os.path.join(self.data_dir, ZORI_CITY_SA)
        if os.path.exists(filepath):
            try:
                self._zori_city = pd.read_csv(filepath, dtype=str)
                print(f"  Loaded ZORI City: {len(self._zori_city)} regions")
            except Exception as e:
                print(f"  Warning: Could not load {filepath}: {e}")
                self._zori_city = None
    
    def _load_growth(self) -> None:
        """Load Zillow Value Forecast growth data."""
        filepath = os.path.join(self.data_dir, ZHVF_GROWTH_ZIP)
        if os.path.exists(filepath):
            try:
                self._growth_zip = pd.read_csv(filepath, dtype=str)
                self._growth_zip['RegionName'] = self._growth_zip['RegionName'].astype(str).str.zfill(5)
                print(f"  Loaded Growth ZIP: {len(self._growth_zip)} regions")
            except Exception as e:
                print(f"  Warning: Could not load {filepath}: {e}")
                self._growth_zip = None
    
    def _load_metro(self) -> None:
        """Load Metro-level data."""
        filepath = os.path.join(self.data_dir, METRO_MLP)
        if os.path.exists(filepath):
            try:
                self._metro_data = pd.read_csv(filepath, dtype=str)
                print(f"  Loaded Metro MLP: {len(self._metro_data)} metros")
            except Exception as e:
                print(f"  Warning: Could not load {filepath}: {e}")
                self._metro_data = None
    
    def _load_city_neighborhood(self) -> None:
        """Load city and neighborhood level ZHVI."""
        # City
        filepath = os.path.join(self.data_dir, ZHVI_CITY_SFRCONDO_TIER_MID)
        if os.path.exists(filepath):
            try:
                self._zhvi_city = pd.read_csv(filepath, dtype=str)
                print(f"  Loaded ZHVI City: {len(self._zhvi_city)} cities")
            except Exception as e:
                print(f"  Warning: Could not load {filepath}: {e}")
                self._zhvi_city = None
        
        # Neighborhood
        filepath = os.path.join(self.data_dir, ZHVI_NEIGHBORHOOD_SFR)
        if os.path.exists(filepath):
            try:
                self._zhvi_neighborhood = pd.read_csv(filepath, dtype=str)
                print(f"  Loaded ZHVI Neighborhood: {len(self._zhvi_neighborhood)} neighborhoods")
            except Exception as e:
                print(f"  Warning: Could not load {filepath}: {e}")
                self._zhvi_neighborhood = None
    
    def _load_county(self) -> None:
        """Load county-level ZHVI for fallback."""
        filepath = os.path.join(self.data_dir, ZHVI_COUNTY_SFR)
        if os.path.exists(filepath):
            try:
                self._county_zhvi = pd.read_csv(filepath, dtype=str)
                print(f"  Loaded ZHVI County: {len(self._county_zhvi)} counties")
            except Exception as e:
                print(f"  Warning: Could not load {filepath}: {e}")
                self._county_zhvi = None
    
    def _normalize_zip(self, zip_code: str) -> str:
        """Normalize ZIP code to 5-digit string (handle both padded and non-padded)."""
        return str(zip_code).zfill(5)
    
    def get_arv_for_zip(self, zip_code: str, beds: Optional[int] = None) -> Optional[Dict[str, Any]]:
        """
        Get After Repair Value (ARV) for a ZIP code.
        
        Args:
            zip_code: 5-digit ZIP code
            beds: Number of bedrooms (3 or 4) for bedroom-specific ZHVI
            
        Returns:
            Dict with 'arv', 'source', 'city', 'county' keys, or None if not found
        """
        if not self._loaded:
            self.load_all()
        
        zip_str = self._normalize_zip(zip_code)
        
        # Try bedroom-specific ZHVI first
        if beds == 3 and self._zhvi_zip_bdr3 is not None:
            df = self._zhvi_zip_bdr3[self._zhvi_zip_bdr3['RegionName'] == zip_str]
            if len(df) > 0:
                date_cols = self._get_date_columns(df)
                arv = self._get_latest_value(df.iloc[0], date_cols)
                if arv:
                    return {
                        'arv': arv,
                        'source': 'ZHVI_ZIP_BDR3',
                        'city': df.iloc[0].get('City'),
                        'county': df.iloc[0].get('CountyName'),
                        'metro': df.iloc[0].get('Metro')
                    }
        
        if beds == 4 and self._zhvi_zip_bdr4 is not None:
            df = self._zhvi_zip_bdr4[self._zhvi_zip_bdr4['RegionName'] == zip_str]
            if len(df) > 0:
                date_cols = self._get_date_columns(df)
                arv = self._get_latest_value(df.iloc[0], date_cols)
                if arv:
                    return {
                        'arv': arv,
                        'source': 'ZHVI_ZIP_BDR4',
                        'city': df.iloc[0].get('City'),
                        'county': df.iloc[0].get('CountyName'),
                        'metro': df.iloc[0].get('Metro')
                    }
        
        # Fall back to general ZIP ZHVI
        if self._zhvi_zip is not None:
            df = self._zhvi_zip[self._zhvi_zip['RegionName'] == zip_str]
            if len(df) > 0:
                date_cols = self._get_date_columns(df)
                arv = self._get_latest_value(df.iloc[0], date_cols)
                if arv:
                    return {
                        'arv': arv,
                        'source': 'ZHVI_ZIP_SFR',
                        'city': df.iloc[0].get('City'),
                        'county': df.iloc[0].get('CountyName'),
                        'metro': df.iloc[0].get('Metro')
                    }
        
        return None
    
    def get_rent_for_zip(self, zip_code: str) -> Optional[Dict[str, Any]]:
        """
        Get rental estimate for a ZIP code from ZORI.
        
        Args:
            zip_code: 5-digit ZIP code
            
        Returns:
            Dict with 'rent', 'source', 'city' keys, or None if not found
        """
        if not self._loaded:
            self.load_all()
        
        zip_str = self._normalize_zip(zip_code)
        
        # Try ZIP-level ZORI first
        if self._zori_zip is not None:
            df = self._zori_zip[self._zori_zip['RegionName'] == zip_str]
            if len(df) > 0:
                date_cols = self._get_date_columns(df)
                rent = self._get_latest_value(df.iloc[0], date_cols)
                if rent:
                    return {
                        'rent': rent,
                        'source': 'ZORI_ZIP',
                        'city': df.iloc[0].get('City')
                    }
        
        return None
    
    def get_rent_for_city(self, city: str, state: str = "TX") -> Optional[Dict[str, Any]]:
        """
        Get rental estimate for a city from ZORI.
        
        Args:
            city: City name
            state: State abbreviation (default: TX)
            
        Returns:
            Dict with 'rent', 'source' keys, or None if not found
        """
        if not self._loaded:
            self.load_all()
        
        if self._zori_city is not None:
            city_normalized = city.strip().lower()
            # Try exact match first
            row = self._zori_city[self._zori_city['City'].str.strip().str.lower() == city_normalized]
            if len(row) > 0:
                date_cols = self._get_date_columns(row.iloc[0])
                rent = self._get_latest_value(row.iloc[0], date_cols)
                if rent:
                    return {
                        'rent': rent,
                        'source': 'ZORI_CITY'
                    }
        
        return None
    
    def get_growth_for_zip(self, zip_code: str) -> Optional[Dict[str, Any]]:
        """
        Get value growth forecast for a ZIP code.
        
        Args:
            zip_code: 5-digit ZIP code
            
        Returns:
            Dict with 'growth_pct' (annual), 'source' keys, or None if not found
        """
        if not self._loaded:
            self.load_all()
        
        zip_str = self._normalize_zip(zip_code)
        
        if self._growth_zip is not None:
            df = self._growth_zip[self._growth_zip['RegionName'] == zip_str]
            if len(df) > 0:
                date_cols = self._get_date_columns(df)
                # Growth is typically already a percentage
                growth = self._get_latest_value(df.iloc[0], date_cols)
                if growth:
                    return {
                        'growth_pct': float(growth),
                        'source': 'ZHVF_GROWTH'
                    }
        
        return None
    
    def get_metro_data(self, metro_name: str) -> Optional[Dict[str, Any]]:
        """
        Get Metro-level data (median list price, etc.).
        
        Args:
            metro_name: Metro area name
            
        Returns:
            Dict with metro metrics, or None if not found
        """
        if not self._loaded:
            self.load_all()
        
        if self._metro_data is not None:
            metro_normalized = metro_name.strip().lower()
            df = self._metro_data[self._metro_data['RegionName'].str.strip().str.lower() == metro_normalized]
            if len(df) > 0:
                date_cols = self._get_date_columns(df)
                mlp = self._get_latest_value(df.iloc[0], date_cols)
                if mlp:
                    return {
                        'median_list_price': float(mlp),
                        'source': 'METRO_MLP'
                    }
        
        return None
    
    def get_market_data(self, zip_code: str, beds: Optional[int] = None, 
                        city: Optional[str] = None) -> Dict[str, Any]:
        """
        Get comprehensive market data for a property.
        
        Args:
            zip_code: 5-digit ZIP code
            beds: Number of bedrooms (3 or 4)
            city: City name (for fallback lookup)
            
        Returns:
            Dict with ARV, rent, growth, and metadata
        """
        if not self._loaded:
            self.load_all()
        
        result = {
            'arv': None,
            'arv_source': None,
            'rent': None,
            'rent_source': None,
            'growth_pct': None,
            'growth_source': None,
            'city': None,
            'county': None,
            'metro': None,
            'confidence': 0.0
        }
        
        # Get ARV
        arv_data = self.get_arv_for_zip(zip_code, beds)
        if arv_data:
            result['arv'] = arv_data['arv']
            result['arv_source'] = arv_data['source']
            result['city'] = arv_data.get('city')
            result['county'] = arv_data.get('county')
            result['metro'] = arv_data.get('metro')
            result['confidence'] += 0.4
        
        # Get rent
        rent_data = self.get_rent_for_zip(zip_code)
        if rent_data:
            result['rent'] = rent_data['rent']
            result['rent_source'] = rent_data['source']
            result['confidence'] += 0.3
        elif city:
            # Fall back to city-level rent
            city_rent = self.get_rent_for_city(city)
            if city_rent:
                result['rent'] = city_rent['rent']
                result['rent_source'] = city_rent['source']
                result['confidence'] += 0.2
        
        # Get growth
        growth_data = self.get_growth_for_zip(zip_code)
        if growth_data:
            result['growth_pct'] = growth_data['growth_pct']
            result['growth_source'] = growth_data['source']
            result['confidence'] += 0.2
        
        # Cap confidence at 1.0
        result['confidence'] = min(result['confidence'], 1.0)
        
        return result


# ============================================================
# SINGLETON INSTANCE FOR EASY IMPORT
# ============================================================

_default_loader = None

def get_zillow_loader(data_dir: str = ".") -> ZillowDataLoader:
    """Get or create the default Zillow data loader instance."""
    global _default_loader
    if _default_loader is None:
        _default_loader = ZillowDataLoader(data_dir)
    return _default_loader


# ============================================================
# CONVENIENCE FUNCTIONS
# ============================================================

def get_arv(zip_code: str, beds: Optional[int] = None) -> Optional[float]:
    """Quick function to get ARV for a ZIP code."""
    loader = get_zillow_loader()
    data = loader.get_arv_for_zip(zip_code, beds)
    return data['arv'] if data else None


def get_rent(zip_code: str) -> Optional[float]:
    """Quick function to get rent for a ZIP code."""
    loader = get_zillow_loader()
    data = loader.get_rent_for_zip(zip_code)
    return data['rent'] if data else None


def get_market_data(zip_code: str, beds: Optional[int] = None, 
                    city: Optional[str] = None) -> Dict[str, Any]:
    """Quick function to get all market data for a property."""
    loader = get_zillow_loader()
    return loader.get_market_data(zip_code, beds, city)


# ============================================================
# MAIN TEST
# ============================================================

if __name__ == "__main__":
    # Test the loader
    loader = ZillowDataLoader()
    loader.load_all()
    
    # Test with sample ZIP codes
    test_zips = ['75701', '75601', '75702']
    
    print("\n=== TEST: ARV Lookup ===")
    for z in test_zips:
        arv = loader.get_arv_for_zip(z)
        print(f"ZIP {z}: ARV=${arv['arv']:,.0f}" if arv else f"ZIP {z}: Not found")
    
    print("\n=== TEST: Rent Lookup ===")
    for z in test_zips:
        rent = loader.get_rent_for_zip(z)
        print(f"ZIP {z}: Rent=${rent['rent']:,.0f}" if rent else f"ZIP {z}: Not found")
    
    print("\n=== TEST: Full Market Data ===")
    for z in test_zips:
        data = loader.get_market_data(z, beds=3)
        print(f"ZIP {z}: ARV=${data['arv']:,.0f}, Rent=${data['rent']:,.0f}, "
              f"Growth={data['growth_pct']:.1f}%, Conf={data['confidence']:.1f}")