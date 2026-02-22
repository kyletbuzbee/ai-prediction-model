#!/usr/bin/env python3
"""
predict_enhanced.py - BRRR Deal Analyzer for East Texas Properties

Uses all available market signals to generate:
  - ARV (bedroom-specific Zillow ZHVI, growth-adjusted)
  - Rent (ZORI + FMR validation)
  - Rehab cost estimate (from listing notes/description)
  - MAX OFFER PRICE (BRRR 75% rule)
  - Deal quality tier (PLATINUM/GOLD/SILVER/STANDARD/REJECTED)

Outputs:
  predictions_final.jsonl  - one JSON object per line (streaming)
  predictions_for_app.json - JSON array for Next.js app
"""
import json
import os
import pandas as pd
import numpy as np

from fmr_loader import FMRLoader
from rehab_estimator import analyze_property_condition, calculate_adjusted_arv
from deal_learning import DealLearner

IN = "features_east_tx_v2.csv"
OUT_JSONL = "predictions_final.jsonl"
OUT_JSON  = "predictions_for_app.json"

DATA_DIR = "data_folder"

# ---------------------------------------------
# Initialize support modules
# ---------------------------------------------

print("Initializing FMR loader...")
fmr = FMRLoader(data_dir=DATA_DIR)

print("Initializing deal learner...")
learner = DealLearner()

# ---------------------------------------------
# Load feature file
# ---------------------------------------------

if not os.path.exists(IN):
    raise SystemExit(f"Missing {IN} - run the pipeline first (python run_pipeline.py)")

df = pd.read_csv(IN)
print(f"Loaded {len(df)} properties from {IN}")

# ---------------------------------------------
# ARV CALCULATION
# ARV = bedroom-specific ZHVI (zhvi_used), adjusted for market trajectory
# ---------------------------------------------

def estimate_arv(row):
    """
    Estimate After Repair Value using bedroom-specific ZHVI + growth forecast.
    Returns (arv, source_description)
    """
    zhvi = pd.to_numeric(row.get('zhvi_used'), errors='coerce')
    growth_pct = pd.to_numeric(row.get('growth_pct'), errors='coerce')
    price = pd.to_numeric(row.get('price'), errors='coerce')

    if pd.isna(zhvi) or zhvi <= 0:
        # Fallback: use price x 1.15 as minimum ARV estimate
        if pd.notna(price) and price > 0:
            return price * 1.15, 'price_based_fallback'
        return None, 'no_data'

    arv = float(zhvi)

    # Apply growth forecast adjustment (if property will appreciate)
    if pd.notna(growth_pct) and not pd.isna(growth_pct):
        # growth_pct is the 12-month forward forecast from Zillow
        arv = arv * (1 + float(growth_pct) / 100)

    # For distressed properties (price << ZHVI), preserve upside
    if pd.notna(price) and price > 0:
        price_to_arv = price / arv
        if price_to_arv < 0.55:
            source = 'distressed_zhvi_adjusted'
        elif price_to_arv < 0.75:
            source = 'below_market_zhvi'
        else:
            source = 'market_rate_zhvi'
    else:
        source = 'zhvi_no_price'

    return arv, source


# ---------------------------------------------
# RENT CALCULATION
# Preference: ZORI > FMR 3br > ZHVI-based rule
# ---------------------------------------------

def estimate_rent(row, arv):
    """
    Estimate monthly rent.
    Returns (rent, source, fmr_validation)
    """
    rent_used = pd.to_numeric(row.get('rent_used'), errors='coerce')
    rent_imputed = pd.to_numeric(row.get('rent_imputed'), errors='coerce')
    county = row.get('county', '') or ''
    if not isinstance(county, str): county = ''
    city = row.get('city', '') or ''
    if not isinstance(city, str): city = ''
    beds = pd.to_numeric(row.get('beds'), errors='coerce')
    bedrooms = int(beds) if pd.notna(beds) else 3  # default 3BR

    # Get FMR validation regardless of rent source
    fmr_validation = None
    fmr_floor = None
    if pd.notna(rent_used) and rent_used > 100:
        fmr_validation = fmr.validate_rent(rent_used, county=county, city=city, bedrooms=bedrooms)
    
    # Get FMR estimate for floor
    fmr_data = fmr.validate_rent(1000, county=county, city=city, bedrooms=bedrooms)
    if fmr_data and fmr_data.get('fmr_amount'):
        fmr_floor = fmr_data['fmr_amount']

    # Primary: ZORI rent (actual market rent index)
    if pd.notna(rent_used) and rent_used > 100:
        rent = float(rent_used)
        source = 'zori'
        # Apply FMR floor: never predict below HUD fair market rent
        if fmr_floor and rent < fmr_floor * 0.85:
            rent = fmr_floor * 0.90
            source = 'zori_fmr_floor_applied'
        return rent, source, fmr_validation

    # Secondary: FMR for bedroom count
    if fmr_floor and fmr_floor > 0:
        rent = fmr_floor * 0.95  # slightly below FMR (market reality)
        fmr_validation = fmr.validate_rent(rent, county=county, city=city, bedrooms=bedrooms)
        return rent, 'fmr_derived', fmr_validation

    # Tertiary: imputed rent from ZHVI
    if pd.notna(rent_imputed) and rent_imputed > 100:
        return float(rent_imputed), 'imputed', None

    # Last resort: 0.8% of ARV monthly (gross yield rule)
    if arv and arv > 0:
        return arv * 0.008, 'arv_yield_rule', None

    return None, 'no_data', None


# ---------------------------------------------
# BRRR OFFER CALCULATION
# Standard BRRR: Max Offer = ARV x 0.75 - Rehab - Closing Costs
# ---------------------------------------------

CLOSING_COST_PCT = 0.03  # 3% purchase + refi closing costs

def calculate_brrr_offers(arv, rehab_cost):
    """
    Calculate max offer prices at different risk thresholds.
    Conservative (70%): pulls all money out with buffer
    Standard (75%):     standard BRRR cash-out refi target
    Aggressive (80%):   requires strong market / fast appreciation
    """
    if not arv or arv <= 0:
        return None, None, None

    closing = arv * CLOSING_COST_PCT
    rehab = rehab_cost if rehab_cost and not pd.isna(rehab_cost) else 0

    conservative = (arv * 0.70) - rehab - closing
    standard     = (arv * 0.75) - rehab - closing
    aggressive   = (arv * 0.80) - rehab - closing

    # Floor: never negative
    return max(conservative, 0) or None, max(standard, 0) or None, max(aggressive, 0) or None


# ---------------------------------------------
# DEAL QUALITY SCORING
# ---------------------------------------------

def score_deal(price, arv, rent, rehab_cost, max_offer_standard):
    """
    Returns (deal_quality, equity_pct, gross_yield, cash_on_cash)
    """
    if not price or not arv or price <= 0 or arv <= 0:
        return 'UNKNOWN', None, None, None

    equity_pct = ((arv - price) / arv) * 100

    annual_rent = (rent * 12) if rent else 0
    gross_yield = (annual_rent / price * 100) if price > 0 else 0

    rehab = rehab_cost or 0
    total_invested = price + rehab
    noi = annual_rent * 0.60  # 40% expense ratio (taxes, insurance, vacancy, maintenance)
    cash_on_cash = (noi / total_invested * 100) if total_invested > 0 else 0

    # Must pass max offer test
    if max_offer_standard and price > max_offer_standard * 1.10:
        return 'OVERPRICED', equity_pct, gross_yield, cash_on_cash

    # Tier based on equity potential and yield
    if equity_pct >= 35 and gross_yield >= 9:
        quality = 'PLATINUM'
    elif equity_pct >= 25 and gross_yield >= 7:
        quality = 'GOLD'
    elif equity_pct >= 15 and gross_yield >= 5:
        quality = 'SILVER'
    elif equity_pct >= 5:
        quality = 'STANDARD'
    else:
        quality = 'REJECTED'

    return quality, round(equity_pct, 1), round(gross_yield, 2), round(cash_on_cash, 2)


# ---------------------------------------------
# CONFIDENCE SCORING
# ---------------------------------------------

def score_confidence(row, arv_source, rent_source):
    score = 0.2  # base
    if arv_source not in ('no_data', 'price_based_fallback'):
        score += 0.3
    if pd.notna(row.get('growth_pct')):
        score += 0.1
    if rent_source in ('zori', 'fmr_derived'):
        score += 0.25
    elif rent_source == 'imputed':
        score += 0.10
    if pd.notna(row.get('price')) and row['price'] > 0:
        score += 0.10
    if pd.notna(row.get('sqft')) and row['sqft'] > 0:
        score += 0.05
    return round(min(score, 1.0), 2)


# ---------------------------------------------
# MAIN PREDICTION LOOP
# ---------------------------------------------

results = []

# Remove old outputs
for f in [OUT_JSONL, OUT_JSON]:
    if os.path.exists(f):
        os.remove(f)

counters = {'PLATINUM': 0, 'GOLD': 0, 'SILVER': 0, 'STANDARD': 0, 'OVERPRICED': 0, 'REJECTED': 0, 'UNKNOWN': 0}

for idx, row in df.iterrows():
    pid = row.get('property_id', f'p{idx:04d}')
    price = pd.to_numeric(row.get('price'), errors='coerce')
    sqft  = pd.to_numeric(row.get('sqft'),  errors='coerce')
    notes = str(row.get('notes', '') or '')

    # 1) ARV
    arv, arv_source = estimate_arv(row)

    # 2) Rehab estimation from notes
    rehab = analyze_property_condition(notes if notes else None, sqft=sqft if pd.notna(sqft) else None)
    rehab_cost = rehab['cost_estimate']
    rehab_tier = rehab['tier']

    # 3) Adjusted ARV (subtract rehab buffer)
    if arv and rehab_cost:
        arv_adj_data = calculate_adjusted_arv(arv, rehab_cost, rehab_tier)
        arv_adjusted = arv_adj_data['adjusted_arv']
    else:
        arv_adjusted = arv

    # 4) Rent
    rent, rent_source, fmr_val = estimate_rent(row, arv_adjusted)

    # 5) Apply deal learning bias corrections
    try:
        pred_dict = {'predicted_arv': arv_adjusted, 'predicted_rent': rent}
        corrections = learner.apply_corrections(pred_dict)
        if corrections:
            arv_adjusted = corrections.get('corrected_arv', arv_adjusted)
            rent = corrections.get('corrected_rent', rent)
    except Exception:
        pass

    # 6) BRRR offer prices
    offer_conservative, offer_standard, offer_aggressive = calculate_brrr_offers(arv_adjusted, rehab_cost)

    # 7) Deal scoring
    deal_quality, equity_pct, gross_yield, coc = score_deal(
        float(price) if pd.notna(price) else None,
        arv_adjusted,
        rent,
        rehab_cost,
        offer_standard
    )
    counters[deal_quality] = counters.get(deal_quality, 0) + 1

    # 8) Confidence
    confidence = score_confidence(row, arv_source, rent_source)

    out = {
        "property_id":          pid,
        "address":               row.get('address', ''),
        "city":                  row.get('city', ''),
        "zip":                   row.get('zip', ''),
        "county":                row.get('county', ''),

        # Input data
        "input_price":           round(float(price), 0) if pd.notna(price) else None,
        "beds":                  int(row['beds']) if pd.notna(row.get('beds')) else None,
        "baths":                 float(row['baths']) if pd.notna(row.get('baths')) else None,
        "sqft":                  int(sqft) if pd.notna(sqft) else None,
        "days_on_market":        row.get('days_on_market'),
        "has_price_cut":         bool(row.get('has_price_cut', False)),

        # Market data
        "zhvi_used":             round(float(row['zhvi_used']), 0) if pd.notna(row.get('zhvi_used')) else None,
        "market_growth_pct":     round(float(row['growth_pct']), 2) if pd.notna(row.get('growth_pct')) else None,
        "zhvi_3mo_pct":          round(float(row['zhvi_3mo_pct']), 2) if pd.notna(row.get('zhvi_3mo_pct')) else None,
        "zhvi_12mo_pct":         round(float(row['zhvi_12mo_pct']), 2) if pd.notna(row.get('zhvi_12mo_pct')) else None,
        "inventory":             row.get('inventory_latest'),

        # ARV
        "arv_estimate":          round(arv, 0) if arv else None,
        "arv_adjusted":          round(arv_adjusted, 0) if arv_adjusted else None,
        "arv_source":            arv_source,

        # Rehab
        "rehab_tier":            rehab_tier,
        "rehab_confidence":      rehab['confidence'],
        "rehab_cost_estimate":   round(rehab_cost, 0) if rehab_cost else None,
        "rehab_triggers":        rehab['triggers_found'],

        # Rent
        "rent_estimate":         round(rent, 0) if rent else None,
        "rent_source":           rent_source,
        "fmr_validation":        fmr_val,

        # BRRR Offer Prices
        "max_offer_conservative": round(offer_conservative, 0) if offer_conservative else None,
        "max_offer_standard":     round(offer_standard, 0) if offer_standard else None,
        "max_offer_aggressive":   round(offer_aggressive, 0) if offer_aggressive else None,

        # Deal metrics
        "deal_quality":          deal_quality,
        "equity_pct":            equity_pct,
        "gross_yield":           gross_yield,
        "cash_on_cash":          coc,
        "confidence":            confidence,

        # Recommendation
        "recommendation": (
            f"Offer ${offer_standard:,.0f}-${offer_aggressive:,.0f} (BRRR standard-aggressive)"
            if offer_standard and offer_aggressive and deal_quality not in ('REJECTED', 'OVERPRICED', 'UNKNOWN')
            else "Pass - does not meet BRRR criteria" if deal_quality in ('REJECTED', 'OVERPRICED')
            else "Insufficient data for offer recommendation"
        ),
    }

    results.append(out)
    with open(OUT_JSONL, "a", encoding="utf-8") as f:
        f.write(json.dumps(out) + "\n")


# Write JSON array for app
with open(OUT_JSON, "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2)


# ---------------------------------------------
# SUMMARY REPORT
# ---------------------------------------------

print(f"\n{'='*60}")
print(f"  BRRR DEAL ANALYSIS COMPLETE")
print(f"{'='*60}")
print(f"  Properties analyzed:   {len(results)}")
print(f"\n  Deal Quality Breakdown:")
for tier in ['PLATINUM', 'GOLD', 'SILVER', 'STANDARD', 'OVERPRICED', 'REJECTED', 'UNKNOWN']:
    count = counters.get(tier, 0)
    if count:
        bar = '#' * count
        print(f"    {tier:<12}  {count:>3}  {bar}")

# Top deals
actionable = [r for r in results if r['deal_quality'] in ('PLATINUM', 'GOLD', 'SILVER')]
if actionable:
    print(f"\n  Top {min(5, len(actionable))} BRRR Opportunities:")
    actionable.sort(key=lambda x: (x.get('equity_pct') or 0), reverse=True)
    for r in actionable[:5]:
        addr = r['address'][:45].ljust(45)
        print(f"    {addr}  ARV=${r['arv_adjusted']:>9,.0f}  MaxOffer=${r['max_offer_standard']:>9,.0f}  "
              f"Yield={r['gross_yield']}%  [{r['deal_quality']}]")

print(f"\n  Output files:")
print(f"    {OUT_JSONL}  ({len(results)} records, streaming)")
print(f"    {OUT_JSON}   (JSON array for app)")
print(f"{'='*60}\n")
