# BRRR Real Estate Investment Prediction Pipeline - Technical Specification

## Document Purpose
This specification addresses five critical model deficiencies in the real estate investment prediction pipeline and provides implementation guidance for resolving each issue using free/public data sources.

---

## 1. Constant Target Bug - ML Model Recreates Heuristic Formulas

### Problem Description
The LightGBM model in [`predict_lgbm_shap.py`](predict_lgbm_shap.py) predicts mean values because:
- `target_arv = zhvi_latest * 0.90` (derived from ZHVI)
- `target_rent` is derived from ZHVI using the same multiplier
- The model learns to reproduce its input, not actual market values

### Root Cause
Training targets are mathematically derived from the same features used as predictors, creating a circular dependency.

### Solution: Use Price Drop Patterns as Proxy for ARV

Instead of relying on city-wide ZHVI, we calculate "Price Drops as a Percentage":

```python
def calculate_price_drop_ratio(list_price, final_price):
    """
    Use the final listing price after pending/sold as proxy for ARV.
    This gives ML model the variance it needs to learn.
    """
    if pd.isna(final_price) or final_price == 0:
        return None
    return (list_price - final_price) / list_price
```

### Implementation Steps
1. Modify [`simple.py`](simple.py) to calculate price drop ratios
2. Create training targets based on actual market reactions:
   - High price drop (15%+) = distressed property = lower ARV
   - Low/no price drop = correctly priced = closer to ZHVI
3. Add "days on market" as a feature - properties that sit have mispriced ARV

### Files to Modify
- [`simple.py`](simple.py) - Add price drop calculation
- [`train_model.py`](train_model.py) - Use new targets

---

## 2. Closed Loop Deal Data System

### Problem Description
[`deal_outcomes_tracker.json`](deal_outcomes_tracker.json) has `total_deals_tracked: 0`. The model has never been validated against actual closed deals.

### Solution: Manual Logging + Error Learning Loop

#### Step 1: Populate with 10-20 Historical Deals

```json
{
  "deal_outcomes": [
    {
      "property_id": "deal_001",
      "address": "123 Main St, Tyler, TX 75701",
      "purchase_price": 85000,
      "closing_date": "2024-06-15",
      "actual_arv": 142000,
      "actual_appraisal_date": "2024-07-01",
      "renovation_costs": {
        "total": 28500,
        "kitchen": 8500,
        "bathroom": 4200,
        "flooring": 4800,
        "hvac": 6200,
        "roof": 0,
        "other": 4800
      },
      "days_to_rent": 18,
      "actual_monthly_rent": 1450,
      "lease_start_date": "2024-08-01",
      "exit_strategy": "BRRRR",
      "notes": "Excellent condition, minimal rehab needed"
    }
  ]
}
```

#### Step 2: Create Error Learning Loop

```python
def calculate_prediction_error(deal_outcomes_df):
    """
    Learn from historical prediction errors to auto-tune model.
    """
    deal_outcomes_df['arv_error'] = deal_outcomes_df['predicted_arv'] - deal_outcomes_df['actual_arv']
    deal_outcomes_df['rent_error'] = deal_outcomes_df['predicted_rent'] - deal_outcomes_df['actual_monthly_rent']
    
    # Calculate bias correction factors
    arv_bias = deal_outcomes_df['arv_error'].mean()  # Systematic over/under prediction
    rent_bias = deal_outcomes_df['rent_error'].mean()
    
    return {
        'arv_bias_correction': arv_bias,
        'rent_bias_correction': rent_bias,
        'sample_size': len(deal_outcomes_df)
    }
```

#### Step 3: Apply Corrections to Predictions

```python
def apply_deal_outcome_corrections(prediction, corrections):
    """
    Apply learned corrections to new predictions.
    """
    corrected_arv = prediction['predicted_arv'] - corrections['arv_bias_correction']
    corrected_rent = prediction['predicted_rent'] - corrections['rent_bias_correction']
    return {
        **prediction,
        'corrected_arv': corrected_arv,
        'corrected_rent': corrected_rent,
        'corrections_applied': True
    }
```

### Implementation Steps
1. Create [`deal_outcomes_tracker.json`](deal_outcomes_tracker.json) with schema above
2. Add 10-20 historical deals (manual entry)
3. Modify [`predict_enhanced.py`](predict_enhanced.py) to load corrections and apply them

---

## 3. Missing Granular Micro-Market Data

### Problem Description
Currently using county-level Census ACS data. Need hyper-local metrics for accurate predictions.

### Solution: Free Public Data Sources

#### 3A. HUD Fair Market Rents (FMR) - FREE
For Section 8 / rental baseline:

```python
# Load official HUD FMR data
# Download from: https://www.huduser.gov/portal/datasets/fmr.html
HUD_FMR = {
    '75701': {'fmr_0': 695, 'fmr_1': 823, 'fmr_2': 1038, 'fmr_3': 1319, 'fmr_4': 1523},
    '75702': {'fmr_0': 695, 'fmr_1': 823, 'fmr_2': 1038, 'fmr_3': 1319, 'fmr_4': 1523},
    # ... East Texas ZIPs
}
```

#### 3B. County Appraisal Districts (CAD) - FREE
Scraper for Smith County and Gregg County CAD:

```python
def fetch_county_appraisal_data(address):
    """
    Fetch building value vs land value from county CAD.
    Year-over-year building value drop = distress signal.
    """
    # Use BeautifulSoup to scrape CAD website
    # Look for: building_value, land_value, prior_building_value
    # If building_value dropped > 20% YoY = likely distressed
    pass
```

#### 3C. FEMA Flood Maps - FREE
National Flood Hazard Layer integration:

```python
def check_flood_risk(address):
    """
    Check FEMA flood map API.
    Returns: flood_zone, risk_level
    """
    # API: https://www.fema.gov/flood-data/
    pass
```

#### 3D. Walkability Scores - FREE
Walk Score API (free tier):

```python
def get_walkability(address):
    """
    Use walkscore.com free API
    Returns: walk_score, transit_score, bike_score
    """
    pass
```

### Implementation Steps
1. Create [`micro_market_data.py`](micro_market_data.py) - Load all public datasets
2. Create [`hud_fmr_east_tx.csv`](hud_fmr_east_tx.csv) - Download and store HUD data
3. Create [`cad_scraper.py`](cad_scraper.py) - County appraisal scraper
4. Modify [`predict_enhanced.py`](predict_enhanced.py) to use micro-market data

---

## 4. Data Sparsity - Missing Property Details

### Problem Description
57% of properties (214) are missing beds/baths. 100% of Sheet6 properties default to 1,500 sqft.

### Solution: CAD API Integration + Default Elimination

#### Step 1: Create CAD Lookup Function

```python
def fetch_property_details_from_address(address):
    """
    Query county appraisal district for actual property details.
    Returns: sqft, beds, baths, year_built, building_value
    """
    # Smith County CAD: https://www.smith-county.com/
    # Gregg County CAD: https://www.gregg-cad.org/
    pass
```

#### Step 2: Implement Smart Fallbacks (No More City Averages!)

```python
def get_property_details(row):
    """
    Priority: Actual Data > CAD Lookup > Pattern Extraction > Reject
    """
    # Priority 1: Use actual data if available
    if pd.notna(row.get('sqft')) and row['sqft'] > 500:
        return {'sqft': row['sqft'], 'source': 'listing'}
    
    # Priority 2: Try CAD lookup
    cad_data = fetch_property_details_from_address(row['address'])
    if cad_data:
        return {**cad_data, 'source': 'cad'}
    
    # Priority 3: Extract from description patterns
    desc_sqft = extract_sqft_from_description(row.get('description', ''))
    if desc_sqft:
        return {'sqft': desc_sqft, 'source': 'description'}
    
    # Priority 4: Return NULL - DO NOT DEFAULT TO 1500
    # A default destroys yield calculation accuracy
    return {'sqft': None, 'source': 'missing', 'reject_reason': 'insufficient_data'}
```

### Implementation Steps
1. Create [`property_detail_enricher.py`](property_detail_enricher.py) - CAD integration
2. Modify [`combine_data.py`](combine_data.py) - Remove default values, add rejection flag
3. Update prediction logic to reject properties with missing critical data

---

## 5. Rehab Estimation Blind Spot

### Problem Description
The model cannot evaluate property condition. Listing descriptions contain condition hints that are ignored.

### Solution: Keyword Trigger Analysis + Cost Catalog

#### Step 1: Create Rehab Cost Catalog

```json
// rehab_unit_cost_catalog_east_tx.json
{
  "base_costs": {
    "full_rehab": {
      "per_sqft": 25,
      "description": "Complete renovation - walls, floors, fixtures"
    },
    "moderate_rehab": {
      "per_sqft": 15,
      "description": "Update fixtures, paint, flooring"
    },
    "light_rehab": {
      "per_sqft": 8,
      "description": "Cosmetic only - paint, fixtures"
    }
  },
  "multipliers": {
    "high_roof_age": 1.3,
    "old_hvac": 1.2,
    "foundation_issues": 1.5
  }
}
```

#### Step 2: Create Keyword Analysis Function

```python
REHAB_TRIGGERS = {
    # HIGH Rehab Needed (heavy discount to ARV)
    "investor_special": {"tier": "full_rehab", "confidence": 0.9},
    "needs_tlc": {"tier": "full_rehab", "confidence": 0.85},
    "as-is": {"tier": "full_rehab", "confidence": 0.8},
    "fixer_upper": {"tier": "full_rehab", "confidence": 0.9},
    "handyman_special": {"tier": "full_rehab", "confidence": 0.85},
    "cash_only": {"tier": "full_rehab", "confidence": 0.7},
    "structural_issues": {"tier": "full_rehab", "confidence": 0.95},
    "roof_needs_replacement": {"tier": "moderate_rehab", "confidence": 0.8},
    "old_hvac": {"tier": "moderate_rehab", "confidence": 0.75},
    
    # LOW/No Rehab (premium)
    "move_in_ready": {"tier": "light_rehab", "confidence": 0.9},
    "new_roof": {"tier": "light_rehab", "confidence": 0.9},
    "new_hvac": {"tier": "light_rehab", "confidence": 0.9},
    "remodeled": {"tier": "light_rehab", "confidence": 0.85},
    "updated_kitchen": {"tier": "light_rehab", "confidence": 0.8},
    "fresh_paint": {"tier": "light_rehab", "confidence": 0.7},
    "new_flooring": {"tier": "light_rehab", "confidence": 0.7},
    "updated_bathroom": {"tier": "light_rehab", "confidence": 0.75},
}

def analyze_property_condition(description):
    """
    Parse listing description for rehab triggers.
    Returns: estimated_tier, confidence_score, cost_estimate
    """
    if pd.isna(description):
        return {'tier': 'unknown', 'confidence': 0.0, 'cost_per_sqft': 0}
    
    description_lower = description.lower()
    matched_triggers = []
    
    for keyword, trigger_data in REHAB_TRIGGERS.items():
        if keyword in description_lower:
            matched_triggers.append(trigger_data)
    
    if not matched_triggers:
        return {'tier': 'unknown', 'confidence': 0.0, 'cost_per_sqft': 0}
    
    # Use highest severity match
    tier_priority = {'full_rehab': 3, 'moderate_rehab': 2, 'light_rehab': 1}
    best_match = max(matched_triggers, key=lambda x: tier_priority.get(x['tier'], 0))
    
    return {
        'tier': best_match['tier'],
        'confidence': best_match['confidence'],
        'triggers_found': [t['tier'] for t in matched_triggers]
    }
```

#### Step 3: Integrate into Deal Scoring

```python
def calculate_adjusted_arv(arv, rehab_cost, condition_tier):
    """
    Adjust ARV downward by rehab cost before calculating deal score.
    """
    # For full rehab: ARV - rehab_cost * 1.2 (buffer for overruns)
    # For moderate: ARV - rehab_cost * 1.1
    # For light: ARV - rehab_cost
    multiplier = 1.2 if condition_tier == 'full_rehab' else 1.1 if condition_tier == 'moderate_rehab' else 1.0
    
    adjusted_arv = arv - (rehab_cost * multiplier)
    return max(adjusted_arv, arv * 0.5)  # Floor at 50% of original ARV
```

### Implementation Steps
1. Create [`rehab_estimator.py`](rehab_estimator.py) - Keyword analysis
2. Create [`rehab_unit_cost_catalog_east_tx.json`](rehab_unit_cost_catalog_east_tx.json) - Cost catalog
3. Modify [`predict_enhanced.py`](predict_enhanced.py) to apply rehab adjustments

---

## Summary: Implementation Priority

| Priority | Issue | Effort | Impact |
|----------|-------|--------|--------|
| P1 | Rehab Keyword Analysis | Low | High |
| P1 | CAD Property Enrichment | Medium | High |
| P2 | Closed Loop Deal Data | Medium | High |
| P3 | HUD FMR Integration | Low | Medium |
| P3 | Micro-Market Data | High | Medium |
| P4 | Price Drop Patterns | Low | High |

---

## File Manifest

### New Files to Create
1. `rehab_estimator.py` - Keyword-based condition analysis
2. `rehab_unit_cost_catalog_east_tx.json` - Cost reference data
3. `micro_market_data.py` - Public data integrations
4. `hud_fmr_east_tx.csv` - Fair Market Rent data
5. `cad_scraper.py` - County appraisal scraper
6. `property_detail_enricher.py` - Address-to-details lookup

### Files to Modify
1. `simple.py` - Add price drop calculations
2. `predict_enhanced.py` - Add rehab adjustments, micro-market data
3. `predict_lgbm_shap.py` - Use price-drop-based targets
4. `combine_data.py` - Remove default values, add rejection flags
5. `deal_outcomes_tracker.json` - Populate with historical deals

---

*Document Version: 1.0*
*Last Updated: 2026-02-20*