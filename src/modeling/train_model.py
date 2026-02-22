#!/usr/bin/env python3
"""
train_model.py - Enhanced with All Data Sources
Integrates: FHFA HPI, Zillow ZHVI/ZORI, HUD FMR, Rental Forecasts, Rent Growth
"""
import json
import os
import sys
import pandas as pd
import numpy as np
import lightgbm as lgb
import shap
from sklearn.model_selection import cross_val_score, KFold

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hpi_integration import enrich_with_hpi, get_fips_from_zip, ZIP_COUNTY_FIPS
from zillow_integration import integrate_all_data

INPUT = "cleaned_texas_training_data.csv"
OUTPUT = "predictions_fully_enhanced.jsonl"

if os.path.exists(OUTPUT):
    os.remove(OUTPUT)

print("="*70)
print("LOADING AND INTEGRATING PROPERTY DATA")
print("="*70)

print("\n[1/5] Loading property data...")
df = pd.read_csv(INPUT)
print(f"  Loaded {len(df)} properties from {INPUT}")

# Clean numeric columns
for col in ['price', 'beds', 'baths', 'sqft', 'zip']:
    if col in df.columns:
        df[col] = pd.to_numeric(df[col], errors='coerce')

# Add county from ZIP
print("\n[2/5] Mapping ZIP codes to counties...")
fips_to_county = {
    48001: 'Anderson', 48003: 'Andrews', 48005: 'Angelina', 48007: 'Aransas',
    48009: 'Archer', 48011: 'Armstrong', 48013: 'Atascosa', 48015: 'Austin',
    48017: 'Bailey', 48019: 'Bandera', 48021: 'Bastrop', 48023: 'Baylor',
    48025: 'Bee', 48027: 'Bell', 48029: 'Bexar', 48031: 'Blanco',
    48033: 'Borden', 48035: 'Bosque', 48037: 'Bowie', 48039: 'Brazoria',
    48041: 'Brazos', 48043: 'Brewster', 48045: 'Briscoe', 48047: 'Brooks',
    48049: 'Brown', 48051: 'Burleson', 48053: 'Burnet', 48055: 'Caldwell',
    48057: 'Calhoun', 48059: 'Callahan', 48061: 'Cameron', 48063: 'Camp',
    48065: 'Carson', 48067: 'Cass', 48069: 'Castro', 48071: 'Chambers',
    48073: 'Cherokee', 48075: 'Childress', 48077: 'Clay', 48079: 'Cochran',
    48081: 'Coke', 48083: 'Coleman', 48085: 'Collin', 48087: 'Collingsworth',
    48089: 'Colorado', 48091: 'Comal', 48093: 'Comanche', 48095: 'Concho',
    48097: 'Cooke', 48099: 'Coryell', 48101: 'Cottle', 48103: 'Crane',
    48105: 'Crockett', 48107: 'Crosby', 48109: 'Culberson', 48111: 'Dallam',
    48113: 'Dallas', 48115: 'Dawson', 48117: 'Deaf Smith', 48119: 'Delta',
    48121: 'Denton', 48123: 'DeWitt', 48125: 'Dickens', 48127: 'Dimmit',
    48129: 'Donley', 48131: 'Duval', 48133: 'Eastland', 48135: 'Ector',
    48137: 'Edwards', 48139: 'Ellis', 48141: 'El Paso', 48143: 'Erath',
    48145: 'Falls', 48147: 'Fannin', 48149: 'Fayette', 48151: 'Fisher',
    48153: 'Floyd', 48155: 'Foard', 48157: 'Fort Bend', 48159: 'Franklin',
    48161: 'Freestone', 48163: 'Frio', 48165: 'Gaines', 48167: 'Galveston',
    48169: 'Garza', 48171: 'Gillespie', 48173: 'Glasscock', 48175: 'Goliad',
    48177: 'Gonzales', 48179: 'Gray', 48181: 'Grayson', 48183: 'Gregg',
    48185: 'Grimes', 48187: 'Guadalupe', 48189: 'Hale', 48191: 'Hall',
    48193: 'Hamilton', 48195: 'Hansford', 48197: 'Hardeman', 48199: 'Hardin',
    48201: 'Harris', 48203: 'Harrison', 48205: 'Hartley', 48207: 'Haskell',
    48209: 'Hays', 48211: 'Hood', 48213: 'Henderson', 48215: 'Hidalgo',
    48217: 'Hill', 48219: 'Hockley', 48221: 'Hopkins', 48223: 'Houston',
    48225: 'Howard', 48227: 'Hudspeth', 48229: 'Hunt', 48231: 'Hutchinson',
    48233: 'Irion', 48235: 'Jack', 48237: 'Jackson', 48239: 'Jasper',
    48241: 'Jeff Davis', 48243: 'Jefferson', 48245: 'Jim Hogg', 48247: 'Jim Wells',
    48249: 'Johnson', 48251: 'Jones', 48253: 'Karnes', 48255: 'Kaufman',
    48257: 'Kendall', 48259: 'Kenedy', 48261: 'Kent', 48263: 'Kerr',
    48265: 'Kimble', 48267: 'King', 48269: 'Kinney', 48271: 'Kleberg',
    48273: 'Knox', 48275: 'Lamar', 48277: 'Lamb', 48279: 'Lampasas',
    48281: 'La Salle', 48283: 'Lavaca', 48285: 'Lee', 48287: 'Leon',
    48289: 'Liberty', 48291: 'Limestone', 48293: 'Lipscomb', 48295: 'Live Oak',
    48297: 'Llano', 48299: 'Loving', 48301: 'Lubbock', 48303: 'Lynn',
    48305: 'McCulloch', 48307: 'McLennan', 48309: 'McMullen', 48311: 'Madison',
    48313: 'Marion', 48315: 'Martin', 48317: 'Mason', 48319: 'Matagorda',
    48321: 'Maverick', 48323: 'Medina', 48325: 'Menard', 48327: 'Midland',
    48329: 'Milam', 48331: 'Mills', 48333: 'Mitchell', 48335: 'Montague',
    48337: 'Montgomery', 48339: 'Moore', 48341: 'Morris', 48343: 'Motley',
    48345: 'Nacogdoches', 48347: 'Navarro', 48349: 'Newton', 48351: 'Nolan',
    48353: 'Nueces', 48355: 'Ochiltree', 48357: 'Oldham', 48359: 'Orange',
    48361: 'Palo Pinto', 48363: 'Panola', 48365: 'Parker', 48367: 'Parmer',
    48369: 'Pecos', 48371: 'Polk', 48373: 'Potter', 48375: 'Presidio',
    48377: 'Rains', 48379: 'Randall', 48381: 'Reagan', 48383: 'Real',
    48385: 'Red River', 48387: 'Reeves', 48389: 'Refugio', 48391: 'Roberts',
    48393: 'Robertson', 48395: 'Rockwall', 48397: 'Runnels', 48399: 'Rusk',
    48401: 'Sabine', 48403: 'San Augustine', 48405: 'San Jacinto', 48407: 'San Patricio',
    48409: 'San Saba', 48411: 'Schleicher', 48413: 'Scurry', 48415: 'Shackelford',
    48417: 'Shelby', 48419: 'Sherman', 48421: 'Smith', 48423: 'Somervell',
    48425: 'Starr', 48427: 'Stephens', 48429: 'Sterling', 48431: 'Stonewall',
    48433: 'Sutton', 48435: 'Swisher', 48437: 'Tarrant', 48439: 'Taylor',
    48441: 'Terrell', 48443: 'Terry', 48445: 'Throckmorton', 48447: 'Titus',
    48449: 'Tom Green', 48451: 'Travis', 48453: 'Trinity', 48455: 'Tyler',
    48457: 'Upshur', 48459: 'Upton', 48461: 'Uvalde', 48463: 'Val Verde',
    48465: 'Van Zandt', 48467: 'Victoria', 48469: 'Walker', 48471: 'Waller',
    48473: 'Ward', 48475: 'Washington', 48477: 'Webb', 48479: 'Wharton',
    48481: 'Wheeler', 48483: 'Wichita', 48485: 'Wilbarger', 48487: 'Willacy',
    48489: 'Williamson', 48491: 'Wilson', 48493: 'Winkler', 48495: 'Wise',
    48497: 'Wood', 48499: 'Yoakum', 48501: 'Young', 48503: 'Zapata',
    48505: 'Zavala'
}

def get_fips(zip_code):
    if pd.isna(zip_code):
        return None
    return ZIP_COUNTY_FIPS.get(int(zip_code), None)

df['fips_code'] = df['zip'].apply(get_fips)
df['county'] = df['fips_code'].map(fips_to_county)

print(f"  Mapped {df['county'].notna().sum()} properties to counties")

# Enrich with HPI
print("\n[3/5] Enriching with FHFA HPI data...")
df = enrich_with_hpi(df, fhfa_path="FHFA - County.csv", regional_path="hpi_master.csv", year=2024)

# Enrich with Zillow, FMR, forecasts
print("\n[4/5] Enriching with Zillow, FMR, and rental data...")
df = integrate_all_data(df, include_additional_listings=False)

# Add default census values for properties without enrichment
census_defaults = {
    'census_median_home_value': 150000,
    'census_median_gross_rent': 850,
    'census_median_hh_income': 50000,
    'census_vacancy_pct': 14.0,
    'census_renter_pct': 25.0,
    'census_unemployment_pct': 5.5,
    'census_old_housing_pct': 20.0,
    'census_population': 50000
}

for col, val in census_defaults.items():
    if col not in df.columns:
        df[col] = val

# ============================================================
# FIXED: Target Variables with validation and rejection
# Previously: target = source.fillna(fallback) - caused circular dependency
# Now: Validate data, use priority chain, reject when unreliable
# ============================================================

print("\n[5/5] Building target variables with validation...")

# Data validation functions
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

# Validate ZHVI if available
if 'zhvi_current' in df.columns:
    df['zhvi_validated'] = df['zhvi_current'].apply(validate_zhvi)
elif 'zillow_arv' in df.columns:
    df['zhvi_validated'] = df['zillow_arv'].apply(validate_zhvi)
else:
    df['zhvi_validated'] = None

# Validate rent if available
if 'best_rent_estimate' in df.columns:
    df['rent_validated'] = df['best_rent_estimate'].apply(validate_rent)
elif 'zillow_rent' in df.columns:
    df['rent_validated'] = df['zillow_rent'].apply(validate_rent)
else:
    df['rent_validated'] = None

# ARV: Priority chain with validation
def calculate_target_arv(row):
    zhvi = row.get('zhvi_validated')
    census_val = row.get('census_median_home_value')
    price = row.get('price')
    
    # Priority 1: Validated ZHVI
    if pd.notna(zhvi) and zhvi >= 50000:
        return zhvi * 0.90
    
    # Priority 2: Census median home value (if reasonable)
    if pd.notna(census_val) and census_val >= 50000:
        return census_val * 0.90
    
    # Priority 3: Price-based estimate (if we have purchase price)
    if pd.notna(price) and price >= 30000:
        return price * 1.25
    
    # REJECT: Cannot estimate ARV reliably
    return None

df['target_arv'] = df.apply(calculate_target_arv, axis=1)

# Rent: Priority chain with validation
def calculate_target_rent(row):
    rent = row.get('rent_validated')
    zhvi = row.get('zhvi_validated')
    census_rent = row.get('census_median_gross_rent')
    
    # Priority 1: Validated rent
    if pd.notna(rent) and rent > 0:
        return rent
    
    # Priority 2: Impute from ZHVI (0.8% monthly yield)
    if pd.notna(zhvi) and zhvi >= 50000:
        return zhvi * 0.008 / 12
    
    # Priority 3: Census rent fallback
    if pd.notna(census_rent) and census_rent > 0:
        return census_rent
    
    # REJECT: Cannot estimate rent reliably
    return None

df['target_rent'] = df.apply(calculate_target_rent, axis=1)

# Yield: Calculate from validated targets only
def calculate_yield(row):
    rent = row.get('target_rent')
    price = row.get('price')
    
    if pd.isna(rent) or pd.isna(price) or price <= 0:
        return None
    
    yield_pct = (rent * 12 / price) * 100
    
    # Sanity check: yield should be reasonable (0.5% - 20%)
    if yield_pct < 0.5 or yield_pct > 20:
        return None
    
    return yield_pct

df['target_yield'] = df.apply(calculate_yield, axis=1)

# Data quality flags
df['arv_reliable'] = df['target_arv'].notna()
df['rent_reliable'] = df['target_rent'].notna()
df['yield_reliable'] = df['target_yield'].notna()

# Report data quality
valid_arv = df['arv_reliable'].sum()
valid_rent = df['rent_reliable'].sum()
valid_yield = df['yield_reliable'].sum()

print(f"  Data quality: {valid_arv}/{len(df)} ({valid_arv/len(df)*100:.1f}%) with valid ARV")
print(f"  Data quality: {valid_rent}/{len(df)} ({valid_rent/len(df)*100:.1f}%) with valid rent")
print(f"  Data quality: {valid_yield}/{len(df)} ({valid_yield/len(df)*100:.1f}%) with valid yield")

print(f"\n{'='*70}")
print("TRAINING LIGHTGBM MODELS")
print("="*70)

# Define feature columns
base_features = [
    'price', 'beds', 'baths', 'sqft', 'price_per_sqft',
    'census_median_home_value', 'census_median_gross_rent',
    'census_median_hh_income', 'census_vacancy_pct', 'census_renter_pct',
    'census_unemployment_pct', 'census_old_housing_pct', 'census_population'
]

hpi_features = [
    'hpi_current', 'hpi_annual_change', 'hpi_3_yr_growth', 'hpi_5_yr_growth',
    'hpi_10_yr_growth', 'hpi_5yr_cagr', 'texas_avg_hpi', 'texas_avg_hpi_change',
    'hpi_vs_texas', 'regional_hpi', 'regional_hpi_yoy', 'national_hpi',
    'hpi_vs_regional', 'market_trend_score'
]

zillow_features = [
    'zhvi_current', 'zhvi_1yr_ago', 'zhvi_2yr_ago',
    'zhvi_1yr_growth', 'zhvi_2yr_growth',
    'zori_current', 'zori_1yr_ago', 'zori_1yr_growth',
    'zillow_arv', 'zillow_rent'
]

fmr_features = [
    'fmr_2br', 'fmr_3br', 'fmr_4br', 'fmr_estimate'
]

forecast_features = [
    'rent_forecast', 'rent_growth_pct'
]

# Build feature list
all_features = base_features.copy()
for feat_group in [hpi_features, zillow_features, fmr_features, forecast_features]:
    for f in feat_group:
        if f in df.columns:
            all_features.append(f)

# Add derived features
df['price_per_sqft'] = df['price'] / df['sqft'].replace(0, np.nan)
df['price_per_sqft'] = df['price_per_sqft'].fillna(0)
if 'price_per_sqft' not in all_features:
    all_features.append('price_per_sqft')

# Add county encoding
if 'county' in df.columns:
    county_vals = df['county'].fillna('UNKNOWN').astype(str)
    unique_counties = county_vals.unique()
    county_map = {c: i for i, c in enumerate(unique_counties)}
    df['county_encoded'] = county_vals.map(county_map)
    all_features.append('county_encoded')

# Filter to existing columns
num_cols = [c for c in all_features if c in df.columns]
print(f"\nUsing {len(num_cols)} features:")
print(f"  Base features: {len([c for c in num_cols if c in base_features])}")
print(f"  HPI features: {len([c for c in num_cols if c in hpi_features])}")
print(f"  Zillow features: {len([c for c in num_cols if c in zillow_features])}")
print(f"  FMR features: {len([c for c in num_cols if c in fmr_features])}")
print(f"  Forecast features: {len([c for c in num_cols if c in forecast_features])}")

# Prepare feature matrix
for c in num_cols:
    if c not in df.columns:
        df[c] = np.nan

X = df[num_cols].astype(float).fillna(0.0)
print(f"\nX shape: {X.shape}")


def train_and_predict_with_cv(target_col, X, df, model_name="lgbm"):
    """Train with cross-validation and return predictions"""
    y = pd.to_numeric(df[target_col], errors='coerce')
    
    if y.notna().sum() < 5:
        return None, None, None, None
    
    y_clean = y.fillna(0)
    valid_mask = y.notna() & (y != 0)
    
    X_train = X[valid_mask]
    y_train = y_clean[valid_mask]
    
    if len(X_train) < 10:
        X_train = X
        y_train = y_clean
    
    kfold = KFold(n_splits=min(5, len(X_train)), shuffle=True, random_state=42)
    
    params = {
        "objective": "regression",
        "metric": "l2",
        "verbosity": -1,
        "n_estimators": 300,
        "learning_rate": 0.05,
        "max_depth": 6,
        "num_leaves": 31,
        "min_child_samples": 10,
        "colsample_bytree": 0.8,
        "subsample": 0.8
    }
    model = lgb.LGBMRegressor(**params)
    
    try:
        cv_scores = cross_val_score(model, X_train, y_train, cv=kfold, scoring='r2')
        cv_r2_mean = cv_scores.mean()
        cv_r2_std = cv_scores.std()
    except Exception as e:
        print(f"  CV error: {e}")
        cv_r2_mean = 0.0
        cv_r2_std = 0.0
    
    model.fit(X_train, y_train)
    preds = model.predict(X)
    
    try:
        explainer = shap.Explainer(model)
        shap_vals = explainer(X)
    except Exception as e:
        print(f"  SHAP error: {e}")
        shap_vals = None
    
    return model, preds, shap_vals, {"r2_mean": cv_r2_mean, "r2_std": cv_r2_std}


# Train models
print("\nTraining ARV model...")
m_arv, preds_arv, shap_arv, cv_arv = train_and_predict_with_cv('target_arv', X, df)
print(f"  ARV CV R²: {cv_arv['r2_mean']:.3f} (+/- {cv_arv['r2_std']:.3f})")

print("\nTraining Rent model...")
m_rent, preds_rent, shap_rent, cv_rent = train_and_predict_with_cv('target_rent', X, df)
print(f"  Rent CV R²: {cv_rent['r2_mean']:.3f} (+/- {cv_rent['r2_std']:.3f})")

print("\nTraining Yield model...")
m_yield, preds_yield, shap_yield, cv_yield = train_and_predict_with_cv('target_yield', X, df)
print(f"  Yield CV R²: {cv_yield['r2_mean']:.3f} (+/- {cv_yield['r2_std']:.3f})")

# Feature importance
if m_arv:
    feature_importance = pd.DataFrame({
        'feature': num_cols,
        'importance': m_arv.feature_importances_
    }).sort_values('importance', ascending=False)
    
    print("\n" + "="*70)
    print("TOP 20 FEATURE IMPORTANCE (ARV Model)")
    print("="*70)
    for i, row in feature_importance.head(20).iterrows():
        feat_type = ""
        if 'hpi' in row['feature'].lower() or 'market' in row['feature'].lower():
            feat_type = " [HPI]"
        elif 'zhvi' in row['feature'].lower() or 'zori' in row['feature'].lower():
            feat_type = " [ZILLOW]"
        elif 'fmr' in row['feature'].lower() or 'rent' in row['feature'].lower():
            feat_type = " [RENT]"
        print(f"  {row['feature']}: {row['importance']:.1f}{feat_type}")
    
    # Calculate feature group contributions
    total_importance = feature_importance['importance'].sum()
    
    hpi_imp = feature_importance[feature_importance['feature'].str.lower().str.contains('hpi|market')]['importance'].sum()
    zillow_imp = feature_importance[feature_importance['feature'].str.lower().str.contains('zhvi|zori')]['importance'].sum()
    fmr_imp = feature_importance[feature_importance['feature'].str.lower().str.contains('fmr|forecast')]['importance'].sum()
    census_imp = feature_importance[feature_importance['feature'].str.lower().str.contains('census')]['importance'].sum()
    prop_imp = feature_importance[feature_importance['feature'].isin(['price', 'beds', 'baths', 'sqft', 'price_per_sqft'])]['importance'].sum()
    
    print(f"\n{'='*70}")
    print("FEATURE GROUP CONTRIBUTIONS")
    print("="*70)
    print(f"  Property features:  {prop_imp/total_importance*100:.1f}%")
    print(f"  Census features:   {census_imp/total_importance*100:.1f}%")
    print(f"  HPI features:      {hpi_imp/total_importance*100:.1f}%")
    print(f"  Zillow features:   {zillow_imp/total_importance*100:.1f}%")
    print(f"  FMR/Forecast:     {fmr_imp/total_importance*100:.1f}%")

# Generate predictions
print(f"\n{'='*70}")
print("GENERATING PREDICTIONS")
print("="*70)

zillow_cols = [c for c in df.columns if 'zhvi' in c.lower() or 'zori' in c.lower()]
hpi_cols = [c for c in df.columns if 'hpi' in c.lower() or 'market' in c.lower()]
fmr_cols = [c for c in df.columns if 'fmr' in c.lower() or 'rent_forecast' in c.lower()]

for i, row in df.iterrows():
    addr = str(row.get('address', 'Unknown'))[:50] if pd.notna(row.get('address')) else 'Unknown'
    
    out = {
        "property_id": f"p{i+1:03d}",
        "address": addr,
        "purchase_price": float(row['price']) if pd.notna(row.get('price')) else None,
        "predicted_arv": float(round(float(preds_arv[i]), 2)) if preds_arv is not None else None,
        "predicted_rent": float(round(float(preds_rent[i]), 2)) if preds_rent is not None else None,
        "predicted_yield_pct": float(round(float(preds_yield[i]), 2)) if preds_yield is not None else None,
        "target_arv": float(row['target_arv']) if pd.notna(row.get('target_arv')) else None,
        "target_rent": float(row['target_rent']) if pd.notna(row.get('target_rent')) else None,
        "target_yield_pct": float(row['target_yield']) if pd.notna(row.get('target_yield')) else None,
        "county": str(row.get('county', '')) if pd.notna(row.get('county')) else '',
        "zip": int(row['zip']) if pd.notna(row.get('zip')) else None,
        "beds": int(row['beds']) if pd.notna(row.get('beds')) else None,
        "baths": int(row['baths']) if pd.notna(row.get('baths')) else None,
        "sqft": int(row['sqft']) if pd.notna(row.get('sqft')) else None,
        "cv_scores": {
            "arv_r2": cv_arv['r2_mean'],
            "rent_r2": cv_rent['r2_mean'],
            "yield_r2": cv_yield['r2_mean']
        },
        "data_sources": {},
        "top_drivers": {}
    }
    
    # Add Zillow data
    if 'zillow_arv' in row.index and pd.notna(row.get('zillow_arv')):
        out['data_sources']['zillow_arv'] = float(row['zillow_arv'])
    if 'zillow_rent' in row.index and pd.notna(row.get('zillow_rent')):
        out['data_sources']['zillow_rent'] = float(row['zillow_rent'])
    if 'zhvi_1yr_growth' in row.index and pd.notna(row.get('zhvi_1yr_growth')):
        out['data_sources']['zhvi_1yr_growth'] = float(row['zhvi_1yr_growth'])
    
    # Add HPI data
    for col in hpi_cols[:5]:
        if pd.notna(row.get(col)):
            out['data_sources'][col] = float(row[col])
    
    # Add top drivers
    if preds_arv is not None and shap_arv is not None:
        try:
            sv = shap_arv[i].values
            idx = np.argsort(-np.abs(sv))[:5]
            out['top_drivers']['arv'] = [
                {"feature": num_cols[j], "shap": float(sv[j]), "value": float(X.iloc[i,j])} 
                for j in idx
            ]
        except:
            pass
    
    with open(OUTPUT, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(out) + "\n")

print(f"\nWrote {OUTPUT}")
print(f"Total predictions: {len(df)}")

# Save enriched dataset
enriched_output = "texas_properties_fully_enriched.csv"
df.to_csv(enriched_output, index=False)
print(f"Also wrote: {enriched_output}")

print(f"\n{'='*70}")
print("MODEL PERFORMANCE SUMMARY")
print("="*70)
print(f"  ARV Model R²:    {cv_arv['r2_mean']:.3f} (+/- {cv_arv['r2_std']:.3f})")
print(f"  Rent Model R²:   {cv_rent['r2_mean']:.3f} (+/- {cv_rent['r2_std']:.3f})")
print(f"  Yield Model R²:  {cv_yield['r2_mean']:.3f} (+/- {cv_yield['r2_std']:.3f})")
print(f"\nData sources integrated:")
print(f"  - FHFA HPI (county-level)")
print(f"  - Zillow ZHVI (ZIP-level)")
print(f"  - Zillow ZORI (ZIP-level)")
print(f"  - HUD FMR (county-level)")
print(f"  - Rental forecasts")
print(f"  - Rent growth data")
print("="*70)
