#!/usr/bin/env python3
"""
Deal Learning Module
Closed-loop system that learns from historical deal outcomes to improve predictions.

This module:
1. Loads deal_outcomes_tracker.json
2. Calculates prediction bias corrections
3. Applies corrections to new predictions
"""

import json
import os
import pandas as pd
from typing import Dict, Optional, Any, List


class DealLearner:
    """
    Learns from historical deals to improve prediction accuracy.
    """
    
    def __init__(self, deals_file: str = "deal_outcomes_tracker.json"):
        self.deals_file = deals_file
        self.deals = []
        self.metadata = {}
        self.bias_corrections = {
            'arv_bias': 0,
            'rent_bias': 0,
            'sample_size': 0
        }
        self.load_deals()
    
    def load_deals(self) -> None:
        """Load deals from JSON file."""
        if not os.path.exists(self.deals_file):
            print(f"Warning: {self.deals_file} not found. No deal data loaded.")
            return
        
        with open(self.deals_file, 'r') as f:
            data = json.load(f)
        
        self.deals = data.get('deals', [])
        self.metadata = data.get('metadata', {})
        self.bias_corrections = data.get('bias_corrections', {
            'arv_bias': 0,
            'rent_bias': 0,
            'sample_size': 0
        })
        
        print(f"Loaded {len(self.deals)} deals from {self.deals_file}")
    
    def calculate_bias_corrections(self, predicted_arv: Dict[str, float], 
                                    predicted_rent: Dict[str, float]) -> Dict[str, float]:
        """
        Calculate bias corrections by comparing predictions to actuals.
        
        Args:
            predicted_arv: Dict mapping city -> predicted ARV multiplier (e.g., 0.90)
            predicted_rent: Dict mapping city -> predicted rent
            
        Returns:
            Dict with bias correction factors
        """
        if not self.deals:
            return {'arv_bias': 0, 'rent_bias': 0, 'sample_size': 0}
        
        arv_errors = []
        rent_errors = []
        
        for deal in self.deals:
            city = deal.get('city', '').lower()
            purchase_price = deal.get('purchase_price', 0)
            actual_arv = deal.get('actual_arv', 0)
            actual_rent = deal.get('actual_monthly_rent', 0)
            
            if not all([purchase_price > 0, actual_arv > 0]):
                continue
            
            # Calculate predicted ARV (using typical 90% of actual as baseline)
            predicted = purchase_price * predicted_arv.get(city, 0.90)
            
            # Calculate error
            arv_error = (predicted - actual_arv) / actual_arv  # percentage error
            arv_errors.append(arv_error)
            
            # Rent error
            if actual_rent > 0:
                rent_predicted = predicted_rent.get(city, 1200)  # default
                rent_error = (rent_predicted - actual_rent) / actual_rent
                rent_errors.append(rent_error)
        
        if not arv_errors:
            return {'arv_bias': 0, 'rent_bias': 0, 'sample_size': 0}
        
        # Calculate mean bias (systematic over/under prediction)
        arv_bias = sum(arv_errors) / len(arv_errors)
        rent_bias = sum(rent_errors) / len(rent_errors) if rent_errors else 0
        
        self.bias_corrections = {
            'arv_bias': arv_bias,
            'rent_bias': rent_bias,
            'sample_size': len(arv_errors)
        }
        
        print(f"\n=== BIAS CORRECTIONS ===")
        print(f"ARV Bias: {arv_bias:.2%} (systematic over/under prediction)")
        print(f"Rent Bias: {rent_bias:.2%}")
        print(f"Sample Size: {len(arv_errors)} deals")
        
        return self.bias_corrections
    
    def apply_corrections(self, prediction: Dict[str, Any]) -> Dict[str, Any]:
        """
        Apply learned corrections to a prediction.
        
        Args:
            prediction: Dict with predicted_arv, predicted_rent, etc.
            
        Returns:
            Dict with corrected values added
        """
        corrected = prediction.copy()
        
        # Apply ARV correction
        if 'predicted_arv' in prediction and prediction['predicted_arv']:
            corrected['arv_bias_applied'] = self.bias_corrections['arv_bias']
            corrected['arv_bias_correction'] = prediction['predicted_arv'] * self.bias_corrections['arv_bias']
            corrected['corrected_arv'] = prediction['predicted_arv'] - corrected['arv_bias_correction']
        
        # Apply rent correction
        if 'predicted_rent' in prediction and prediction['predicted_rent']:
            corrected['rent_bias_applied'] = self.bias_corrections['rent_bias']
            corrected['rent_bias_correction'] = prediction['predicted_rent'] * self.bias_corrections['rent_bias']
            corrected['corrected_rent'] = prediction['predicted_rent'] - corrected['rent_bias_correction']
        
        return corrected
    
    def get_deal_statistics(self) -> Dict[str, Any]:
        """Get statistics from historical deals."""
        if not self.deals:
            return {}
        
        df = pd.DataFrame(self.deals)
        
        stats = {
            'total_deals': len(self.deals),
            'avg_purchase_price': df['purchase_price'].mean(),
            'avg_actual_arv': df['actual_arv'].mean(),
            'avg_renovation_cost': df['renovation_costs_total'].mean(),
            'avg_monthly_rent': df['actual_monthly_rent'].mean(),
            'avg_days_to_rent': df['days_to_rent'].mean(),
            'avg_gross_yield': df['gross_yield_pct'].mean(),
            'avg_gross_equity': df['gross_equity'].mean(),
            'cities': df['city'].value_counts().to_dict(),
            'exit_strategies': df['exit_strategy'].value_counts().to_dict()
        }
        
        return stats
    
    def add_deal(self, deal: Dict[str, Any]) -> None:
        """Add a new deal to the tracker."""
        self.deals.append(deal)
        self.metadata['total_deals_tracked'] = len(self.deals)
        self.metadata['last_updated'] = pd.Timestamp.now().isoformat()
    
    def save_deals(self) -> None:
        """Save deals back to JSON file."""
        data = {
            'metadata': self.metadata,
            'bias_corrections': self.bias_corrections,
            'deals': self.deals
        }
        
        with open(self.deals_file, 'w') as f:
            json.dump(data, f, indent=2)
        
        print(f"Saved {len(self.deals)} deals to {self.deals_file}")


# ============================================================
# STANDALONE TEST
# ============================================================

if __name__ == "__main__":
    learner = DealLearner()
    
    # Get statistics
    stats = learner.get_deal_statistics()
    
    print("=== DEAL STATISTICS ===")
    print(f"Total Deals: {stats.get('total_deals', 0)}")
    print(f"Avg Purchase Price: ${stats.get('avg_purchase_price', 0):,.0f}")
    print(f"Avg Actual ARV: ${stats.get('avg_actual_arv', 0):,.0f}")
    print(f"Avg Renovation: ${stats.get('avg_renovation_cost', 0):,.0f}")
    print(f"Avg Monthly Rent: ${stats.get('avg_monthly_rent', 0):,.0f}")
    print(f"Avg Days to Rent: {stats.get('avg_days_to_rent', 0):.0f}")
    print(f"Avg Gross Yield: {stats.get('avg_gross_yield', 0):.1f}%")
    print(f"Avg Gross Equity: ${stats.get('avg_gross_equity', 0):,.0f}")
    
    print(f"\nCity Distribution:")
    for city, count in stats.get('cities', {}).items():
        print(f"  {city}: {count}")
    
    print(f"\nExit Strategies:")
    for strategy, count in stats.get('exit_strategies', {}).items():
        print(f"  {strategy}: {count}")
    
    # Calculate bias corrections
    city_arv_mult = {'tyler': 0.90, 'longview': 0.88, 'mineola': 0.85}
    city_rent = {'tyler': 1400, 'longview': 1100, 'mineola': 900}
    
    corrections = learner.calculate_bias_corrections(city_arv_mult, city_rent)
    
    # Test correction on a sample prediction
    sample_prediction = {
        'property_id': 'test_001',
        'city': 'Tyler',
        'predicted_arv': 150000,
        'predicted_rent': 1400
    }
    
    corrected = learner.apply_corrections(sample_prediction)
    
    print(f"\n=== CORRECTION EXAMPLE ===")
    print(f"Original ARV: ${corrected['predicted_arv']:,.0f}")
    print(f"ARV Bias: {corrected['arv_bias_applied']:.2%}")
    print(f"Correction: ${corrected['arv_bias_correction']:,.0f}")
    print(f"Corrected ARV: ${corrected['corrected_arv']:,.0f}")