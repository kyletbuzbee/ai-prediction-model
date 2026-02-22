#!/usr/bin/env python3
"""
Rehab Estimator Module
Analyzes listing descriptions for rehab triggers and estimates renovation costs.

This is a P1 fix - High Impact, Low Effort
Uses keyword analysis to determine property condition without paid APIs.
"""

import pandas as pd
import re
import json
import os
from typing import Dict, Optional, Any

# ============================================================
# REHAB TRIGGER KEYWORDS - Map to severity tiers
# ============================================================

REHAB_TRIGGERS = {
    # HIGH Rehab Needed (full renovation required)
    "investor_special": {"tier": "full_rehab", "confidence": 0.9, "cost_multiplier": 1.4},
    "investor special": {"tier": "full_rehab", "confidence": 0.9, "cost_multiplier": 1.4},
    "needs_tlc": {"tier": "full_rehab", "confidence": 0.85, "cost_multiplier": 1.3},
    "needs tlc": {"tier": "full_rehab", "confidence": 0.85, "cost_multiplier": 1.3},
    "as-is": {"tier": "full_rehab", "confidence": 0.8, "cost_multiplier": 1.3},
    "as is": {"tier": "full_rehab", "confidence": 0.8, "cost_multiplier": 1.3},
    "fixer_upper": {"tier": "full_rehab", "confidence": 0.9, "cost_multiplier": 1.4},
    "fixer upper": {"tier": "full_rehab", "confidence": 0.9, "cost_multiplier": 1.4},
    "handyman_special": {"tier": "full_rehab", "confidence": 0.85, "cost_multiplier": 1.3},
    "handyman special": {"tier": "full_rehab", "confidence": 0.85, "cost_multiplier": 1.3},
    "cash_only": {"tier": "full_rehab", "confidence": 0.7, "cost_multiplier": 1.2},
    "cash only": {"tier": "full_rehab", "confidence": 0.7, "cost_multiplier": 1.2},
    "structural_issues": {"tier": "full_rehab", "confidence": 0.95, "cost_multiplier": 1.5},
    "structural issues": {"tier": "full_rehab", "confidence": 0.95, "cost_multiplier": 1.5},
    "foundation_issues": {"tier": "full_rehab", "confidence": 0.95, "cost_multiplier": 1.5},
    "foundation issues": {"tier": "full_rehab", "confidence": 0.95, "cost_multiplier": 1.5},
    "major_repairs": {"tier": "full_rehab", "confidence": 0.9, "cost_multiplier": 1.4},
    "major repairs": {"tier": "full_rehab", "confidence": 0.9, "cost_multiplier": 1.4},
    "extensive_repair": {"tier": "full_rehab", "confidence": 0.9, "cost_multiplier": 1.4},
    "extensive repair": {"tier": "full_rehab", "confidence": 0.9, "cost_multiplier": 1.4},
    
    # MODERATE Rehab Needed
    "roof_needs_replacement": {"tier": "moderate_rehab", "confidence": 0.8, "cost_multiplier": 1.25},
    "roof needs replacement": {"tier": "moderate_rehab", "confidence": 0.8, "cost_multiplier": 1.25},
    "old_hvac": {"tier": "moderate_rehab", "confidence": 0.75, "cost_multiplier": 1.2},
    "old hvac": {"tier": "moderate_rehab", "confidence": 0.75, "cost_multiplier": 1.2},
    "hvac_needed": {"tier": "moderate_rehab", "confidence": 0.75, "cost_multiplier": 1.2},
    "hvac needed": {"tier": "moderate_rehab", "confidence": 0.75, "cost_multiplier": 1.2},
    "aging_roof": {"tier": "moderate_rehab", "confidence": 0.7, "cost_multiplier": 1.15},
    "aging roof": {"tier": "moderate_rehab", "confidence": 0.7, "cost_multiplier": 1.15},
    "outdated_kitchen": {"tier": "moderate_rehab", "confidence": 0.75, "cost_multiplier": 1.2},
    "outdated kitchen": {"tier": "moderate_rehab", "confidence": 0.75, "cost_multiplier": 1.2},
    "outdated_bathroom": {"tier": "moderate_rehab", "confidence": 0.75, "cost_multiplier": 1.15},
    "outdated bathroom": {"tier": "moderate_rehab", "confidence": 0.75, "cost_multiplier": 1.15},
    "older_roof": {"tier": "moderate_rehab", "confidence": 0.65, "cost_multiplier": 1.1},
    "older roof": {"tier": "moderate_rehab", "confidence": 0.65, "cost_multiplier": 1.1},
    "needs_new_roof": {"tier": "moderate_rehab", "confidence": 0.8, "cost_multiplier": 1.25},
    "needs new roof": {"tier": "moderate_rehab", "confidence": 0.8, "cost_multiplier": 1.25},
    "leaky_roof": {"tier": "moderate_rehab", "confidence": 0.8, "cost_multiplier": 1.25},
    "leaky roof": {"tier": "moderate_rehab", "confidence": 0.8, "cost_multiplier": 1.25},
    
    # LIGHT Rehab (cosmetic updates)
    "move_in_ready": {"tier": "light_rehab", "confidence": 0.9, "cost_multiplier": 0.8},
    "move in ready": {"tier": "light_rehab", "confidence": 0.9, "cost_multiplier": 0.8},
    "move-in-ready": {"tier": "light_rehab", "confidence": 0.9, "cost_multiplier": 0.8},
    "new_roof": {"tier": "light_rehab", "confidence": 0.9, "cost_multiplier": 0.7},
    "new roof": {"tier": "light_rehab", "confidence": 0.9, "cost_multiplier": 0.7},
    "new_hvac": {"tier": "light_rehab", "confidence": 0.9, "cost_multiplier": 0.7},
    "new hvac": {"tier": "light_rehab", "confidence": 0.9, "cost_multiplier": 0.7},
    "hvac_replaced": {"tier": "light_rehab", "confidence": 0.9, "cost_multiplier": 0.7},
    "hvac replaced": {"tier": "light_rehab", "confidence": 0.9, "cost_multiplier": 0.7},
    "remodeled": {"tier": "light_rehab", "confidence": 0.85, "cost_multiplier": 0.75},
    "updated_kitchen": {"tier": "light_rehab", "confidence": 0.8, "cost_multiplier": 0.8},
    "updated kitchen": {"tier": "light_rehab", "confidence": 0.8, "cost_multiplier": 0.8},
    "updated_bathroom": {"tier": "light_rehab", "confidence": 0.75, "cost_multiplier": 0.8},
    "updated bathroom": {"tier": "light_rehab", "confidence": 0.75, "cost_multiplier": 0.8},
    "fresh_paint": {"tier": "light_rehab", "confidence": 0.7, "cost_multiplier": 0.5},
    "fresh paint": {"tier": "light_rehab", "confidence": 0.7, "cost_multiplier": 0.5},
    "new_flooring": {"tier": "light_rehab", "confidence": 0.7, "cost_multiplier": 0.6},
    "new flooring": {"tier": "light_rehab", "confidence": 0.7, "cost_multiplier": 0.6},
    "new_carpet": {"tier": "light_rehab", "confidence": 0.7, "cost_multiplier": 0.5},
    "new carpet": {"tier": "light_rehab", "confidence": 0.7, "cost_multiplier": 0.5},
    "new_appliances": {"tier": "light_rehab", "confidence": 0.8, "cost_multiplier": 0.6},
    "new appliances": {"tier": "light_rehab", "confidence": 0.8, "cost_multiplier": 0.6},
    "updated": {"tier": "light_rehab", "confidence": 0.7, "cost_multiplier": 0.7},
    "recently_renovated": {"tier": "light_rehab", "confidence": 0.85, "cost_multiplier": 0.6},
    "recently renovated": {"tier": "light_rehab", "confidence": 0.85, "cost_multiplier": 0.6},
    "renovated": {"tier": "light_rehab", "confidence": 0.8, "cost_multiplier": 0.7},
    "new_plumbing": {"tier": "light_rehab", "confidence": 0.8, "cost_multiplier": 0.7},
    "new plumbing": {"tier": "light_rehab", "confidence": 0.8, "cost_multiplier": 0.7},
    "electrical_updated": {"tier": "light_rehab", "confidence": 0.8, "cost_multiplier": 0.7},
    "electrical updated": {"tier": "light_rehab", "confidence": 0.8, "cost_multiplier": 0.7},
}

# Base costs per square foot by tier (East Texas market)
BASE_COSTS_PER_SQFT = {
    "full_rehab": 35,      # $35/sqft for complete renovation
    "moderate_rehab": 20,  # $20/sqft for updates
    "light_rehab": 10,     # $10/sqft for cosmetic
    "no_rehab": 0,         # $0/sqft for move-in ready
}

# ============================================================
# MAIN ANALYSIS FUNCTION
# ============================================================

def analyze_property_condition(description: Optional[str], sqft: Optional[float] = None) -> Dict[str, Any]:
    """
    Parse listing description for rehab triggers.
    
    Args:
        description: Property listing description text
        sqft: Property square footage (optional, for cost estimation)
        
    Returns:
        Dictionary with:
        - tier: 'full_rehab', 'moderate_rehab', 'light_rehab', 'no_rehab', or 'unknown'
        - confidence: 0.0-1.0 confidence score
        - triggers_found: List of matched keywords
        - cost_estimate: Estimated renovation cost (if sqft provided)
        - cost_per_sqft: Base cost used
    """
    if not description or pd.isna(description):
        return {
            'tier': 'unknown',
            'confidence': 0.0,
            'triggers_found': [],
            'cost_estimate': None,
            'cost_per_sqft': None,
            'rehab_multiplier': 1.0
        }
    
    description_lower = description.lower()
    matched_triggers = []
    
    # Find all matching triggers
    for keyword, trigger_data in REHAB_TRIGGERS.items():
        if keyword in description_lower:
            matched_triggers.append({
                'keyword': keyword,
                'tier': trigger_data['tier'],
                'confidence': trigger_data['confidence'],
                'multiplier': trigger_data['cost_multiplier']
            })
    
    if not matched_triggers:
        # No triggers found - assume move-in ready (default)
        tier = "no_rehab"
        confidence = 0.5
        cost_per_sqft = BASE_COSTS_PER_SQFT["no_rehab"]
        multiplier = 1.0
    else:
        # Use highest severity match
        tier_priority = {
            'full_rehab': 4, 
            'moderate_rehab': 3, 
            'light_rehab': 2,
            'no_rehab': 1
        }
        
        best_match = max(matched_triggers, key=lambda x: tier_priority.get(x['tier'], 0))
        tier = best_match['tier']
        confidence = best_match['confidence']
        multiplier = best_match['multiplier']
        cost_per_sqft = BASE_COSTS_PER_SQFT.get(tier, 0)
    
    # Calculate cost estimate if sqft provided
    cost_estimate = None
    if sqft and pd.notna(sqft) and sqft > 0:
        cost_estimate = sqft * cost_per_sqft * multiplier
    
    return {
        'tier': tier,
        'confidence': confidence,
        'triggers_found': [m['keyword'] for m in matched_triggers],
        'cost_estimate': cost_estimate,
        'cost_per_sqft': cost_per_sqft,
        'rehab_multiplier': multiplier
    }


def calculate_adjusted_arv(arv: float, rehab_cost: float, condition_tier: str) -> Dict[str, float]:
    """
    Adjust ARV downward by rehab cost before calculating deal score.
    
    Args:
        arv: Original After Repair Value estimate
        rehab_cost: Estimated renovation cost
        condition_tier: Detected condition tier
        
    Returns:
        Dictionary with original and adjusted ARV values
    """
    if pd.isna(arv) or arv <= 0:
        return {'original_arv': arv, 'adjusted_arv': arv, 'equity_buffer': 0}
    
    # Add buffer for cost overruns (rehab always goes over budget)
    buffer_multiplier = {
        'full_rehab': 1.3,      # 30% buffer for full rehab
        'moderate_rehab': 1.2,   # 20% buffer for moderate
        'light_rehab': 1.1,     # 10% buffer for light
        'no_rehab': 1.0,        # No buffer
        'unknown': 1.15         # 15% default buffer
    }
    
    buffer = rehab_cost * buffer_multiplier.get(condition_tier, 1.15)
    adjusted_arv = arv - buffer
    
    # Floor at 50% of original ARV (worst case)
    adjusted_arv = max(adjusted_arv, arv * 0.5)
    
    return {
        'original_arv': arv,
        'adjusted_arv': adjusted_arv,
        'equity_buffer': buffer,
        'effective_discount_pct': ((arv - adjusted_arv) / arv) * 100 if arv > 0 else 0
    }


def apply_rehab_analysis_to_dataframe(df: pd.DataFrame, 
                                      description_col: str = 'description',
                                      sqft_col: str = 'sqft',
                                      arv_col: str = 'zhvi_used') -> pd.DataFrame:
    """
    Apply rehab analysis to a DataFrame of properties.
    
    Args:
        df: DataFrame with property data
        description_col: Name of column containing descriptions
        sqft_col: Name of column containing square footage
        arv_col: Name of column containing ARV estimate
        
    Returns:
        DataFrame with added rehab analysis columns
    """
    # Analyze each property
    rehab_analysis = df.apply(
        lambda row: analyze_property_condition(
            row.get(description_col), 
            row.get(sqft_col)
        ), 
        axis=1, 
        result_type='expand'
    )
    
    # Merge results
    rehab_cols = ['tier', 'confidence', 'triggers_found', 'cost_estimate', 'cost_per_sqft', 'rehab_multiplier']
    for i, col in enumerate(rehab_cols):
        df[f'rehab_{col}'] = rehab_analysis[i]
    
    # Calculate adjusted ARV
    adjusted_arv_results = df.apply(
        lambda row: calculate_adjusted_arv(
            row.get(arv_col, 0),
            row.get('rehab_cost_estimate', 0),
            row.get('rehab_tier', 'unknown')
        ),
        axis=1,
        result_type='expand'
    )
    
    df['arv_adjusted'] = adjusted_arv_results[1]
    df['rehab_buffer'] = adjusted_arv_results[2]
    df['effective_discount_pct'] = adjusted_arv_results[3]
    
    return df


# ============================================================
# STANDALONE TEST
# ============================================================

if __name__ == "__main__":
    # Test with sample descriptions
    test_descriptions = [
        "Investor special! Needs TLC. As-is. Cash only. Great opportunity.",
        "Move-in ready! New roof, new HVAC, fresh paint throughout.",
        "Outdated kitchen and bathroom but solid foundation. Older roof needs attention.",
        "Recently renovated with new flooring and updated appliances.",
        None,  # No description
    ]
    
    print("=== REHAB ESTIMATOR TEST ===\n")
    
    for desc in test_descriptions:
        result = analyze_property_condition(desc, sqft=1500)
        print(f"Description: {desc[:60] if desc else 'None'}...")
        print(f"  Tier: {result['tier']}")
        print(f"  Confidence: {result['confidence']:.2f}")
        print(f"  Triggers: {result['triggers_found']}")
        print(f"  Cost Estimate: ${result['cost_estimate']:,.0f}" if result['cost_estimate'] else "  Cost Estimate: N/A")
        print(f"  Multiplier: {result['rehab_multiplier']}")
        
        # Test ARV adjustment
        if result['cost_estimate']:
            arv_adj = calculate_adjusted_arv(200000, result['cost_estimate'], result['tier'])
            print(f"  Original ARV: ${arv_adj['original_arv']:,.0f}")
            print(f"  Adjusted ARV: ${arv_adj['adjusted_arv']:,.0f}")
            print(f"  Equity Buffer: ${arv_adj['equity_buffer']:,.0f}")
        print()