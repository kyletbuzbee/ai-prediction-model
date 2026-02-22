#!/usr/bin/env python3
"""
pipeline.py - BRRR Analysis Pipeline Orchestrator

Full pipeline from raw CSV inputs to BRRR offer recommendations.

ENHANCED: Added error handling and logging for robustness.
"""
import os
import sys
import argparse
import traceback
import logging
from datetime import datetime
from pathlib import Path

import sys
import os
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

import config
from data_processing import combine_sources, feature_engineering
from enrichment import enrich_details
from modeling import predict

# ---------------------------------------------
# Logging Configuration
# ---------------------------------------------

LOG_DIR = Path(__file__).parent.parent / "logs"
LOG_FILE = LOG_DIR / f"pipeline_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"

def setup_logging():
    """Initialize logging to file and console"""
    LOG_DIR.mkdir(exist_ok=True)
    
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s | %(levelname)s | %(message)s',
        handlers=[
            logging.FileHandler(LOG_FILE),
            logging.StreamHandler(sys.stdout)
        ]
    )
    return logging.getLogger(__name__)

logger = setup_logging()

# ---------------------------------------------
# Helpers
# ---------------------------------------------

def banner(text, char='='):
    line = char * 60
    print(f"\n{line}")
    print(f"  {text}")
    print(line)

def file_exists_and_nonempty(path):
    return os.path.exists(path) and os.path.getsize(path) > 100

def handle_step_error(step_name, error, logger):
    """Centralized error handling for pipeline steps"""
    logger.error(f"ERROR in {step_name}: {str(error)}")
    logger.error(traceback.format_exc())
    return {
        'success': False,
        'step': step_name,
        'error': str(error),
        'log_file': str(LOG_FILE)
    }

# ---------------------------------------------
# Pipeline Steps (with error handling)
# ---------------------------------------------

def run_step_combine_data(force=False):
    """Step 1: Combine property data from multiple sources"""
    step_name = "COMBINE DATA"
    banner("STEP 1: Combine Property Data")
    logger.info("Starting data combination step")
    
    try:
        if force or not file_exists_and_nonempty(config.COMBINED_PROPERTIES_CSV):
            logger.info(f"Running data combination (force={force})")
            combine_sources.run()
            logger.info("Data combination completed successfully")
            print(f"  -> {config.COMBINED_PROPERTIES_CSV.name} created.")
        else:
            print(f"  -> {config.COMBINED_PROPERTIES_CSV.name} exists, skipping.")
            logger.info("Skipping - output file exists")
        
        return {'success': True, 'step': step_name}
    
    except FileNotFoundError as e:
        return handle_step_error(step_name, f"Missing input file: {e}", logger)
    except PermissionError as e:
        return handle_step_error(step_name, f"Permission denied: {e}", logger)
    except Exception as e:
        return handle_step_error(step_name, e, logger)


def run_step_enrich_details(force=False):
    """Step 2: Enrich property details with external data"""
    step_name = "ENRICH DETAILS"
    banner("STEP 2: Enrich Property Details")
    logger.info("Starting enrichment step")
    
    try:
        enrich_details.run(force)
        logger.info("Enrichment completed successfully")
        return {'success': True, 'step': step_name}
    
    except ImportError as e:
        return handle_step_error(step_name, f"Missing dependency: {e}", logger)
    except FileNotFoundError as e:
        return handle_step_error(step_name, f"Missing data file: {e}", logger)
    except Exception as e:
        return handle_step_error(step_name, e, logger)


def run_step_build_features(force=False):
    """Step 3: Build enhanced features for ML training"""
    step_name = "BUILD FEATURES"
    banner("STEP 3: Build Enhanced Features")
    logger.info("Starting feature engineering step")
    
    try:
        feature_engineering.run(force)
        logger.info("Feature engineering completed successfully")
        return {'success': True, 'step': step_name}
    
    except KeyError as e:
        return handle_step_error(step_name, f"Missing expected column: {e}", logger)
    except ValueError as e:
        return handle_step_error(step_name, f"Data validation error: {e}", logger)
    except Exception as e:
        return handle_step_error(step_name, e, logger)


def run_step_predict(force=False):
    """Step 4: Generate BRRR analysis and offer prices"""
    step_name = "PREDICT"
    banner("STEP 4: Generate BRRR Analysis & Offer Prices")
    logger.info("Starting prediction step")
    
    try:
        predict.run(force)
        logger.info("Prediction completed successfully")
        return {'success': True, 'step': step_name}
    
    except FileNotFoundError as e:
        return handle_step_error(step_name, f"Missing model/input file: {e}", logger)
    except Exception as e:
        return handle_step_error(step_name, e, logger)


# ---------------------------------------------
# Main Pipeline
# ---------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="BRRR Pipeline Orchestrator")
    parser.add_argument('--force', action='store_true', help='Re-run all steps')
    parser.add_argument(
        '--step',
        choices=['data', 'enrich', 'features', 'predict'],
        help="Run a specific step"
    )
    args = parser.parse_args()

    banner("BRRR ANALYSIS PIPELINE")
    print(f"  Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    if args.step:
        if args.step == 'data':
            run_step_combine_data(args.force)
        elif args.step == 'enrich':
            run_step_enrich_details(args.force)
        elif args.step == 'features':
            run_step_build_features(args.force)
        elif args.step == 'predict':
            run_step_predict(args.force)
    else:
        # Run full pipeline
        run_step_combine_data(args.force)
        run_step_enrich_details(args.force)
        run_step_build_features(args.force)
        run_step_predict(args.force)

    banner("PIPELINE COMPLETE")
    print(f"  Finished: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

if __name__ == "__main__":
    main()
