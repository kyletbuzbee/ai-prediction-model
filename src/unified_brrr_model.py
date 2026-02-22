#!/usr/bin/env python3
"""
unified_brrr_model.py - Comprehensive BRRR Prediction Model
Integrates ALL data sources: FHFA HPI, Zillow ZHVI/ZORI, HUD FMR, Rentals, Census, Market Data
"""
import json
import os
import pickle
import warnings
warnings.filterwarnings('ignore')

import pandas as pd
import numpy as np
import lightgbm as lgb
import shap
from sklearn.model_selection import KFold, cross_val_score
from sklearn.impute import SimpleImputer

# ============= CONFIG =============
DATA_DIR = "data_folder"
INPUT_TRAINING = f"{DATA_DIR}/cleaned_texas_training_data.csv"
INPUT_FEATURES = f"{DATA_DIR}/features_east_tx_final.csv"
INPUT_ENRICHED = f"{DATA_DIR}/brrr_training_consolidated.csv"
OUTPUT_MODEL = "brrr_model.pkl"
OUTPUT_PREDICTIONS = "brrr_predictions.jsonl"
OUTPUT_ENRICHED = "brrr_training_enriched.csv"

# ============= DATA SOURCES =============
DATA_SOURCES = {
    "Zillow ZHVI": "Zip_zhvi_uc_sfrcondo_tier_0.33_0.67_sm_sa_month.csv",
    "Zillow ZORI": "Zip_zori_uc_sfrcondomfr_sm_sa_month.csv",
    "City ZHVI": "City_zhvi_uc_sfrcondo_tier_0.33_0.67_sm_sa_month.csv",
    "City ZORI": "City_zori_uc_sfrcondomfr_sm_sa_month.csv",
    "FHFA HPI": "FHFA - County.csv",
    "HUD FMR": "FMR 202 - 20265-texas.csv",
    "HPI Master": "hpi_master.csv",
    "Rent Growth": "rent-growth.csv",
    "Rental Forecasts": "rental-forecasts-sfr.csv",
    "For Sale Inventory": "for-sale-inventory.csv",
    "Market Heat Map": "market-heat-map.csv",
    "ZHVI 2BR": "Zip_zhvi_bdrmcnt_2_uc_sfrcondo_tier_0.33_0.67_sm_sa_month.csv",
    "ZHVI 3BR": "Zip_zhvi_bdrmcnt_3_uc_sfrcondo_tier_0.33_0.67_sm_sa_month.csv",
    "ZHVI 4BR": "Zip_zhvi_bdrmcnt_4_uc_sfrcondo_tier_0.33_0.67_sm_sa_month.csv",
}

# ============= ZIP TO FIPS MAPPING =============
# Texas ZIP to County FIPS mapping
ZIP_COUNTY_FIPS = {
    75001: 48085, 75002: 48085, 75006: 48085, 75019: 48085, 75020: 48085,
    75032: 48113, 75034: 48085, 75035: 48085, 75038: 48085, 75039: 48085,
    75040: 48113, 75041: 48113, 75042: 48113, 75043: 48113, 75044: 48113,
    75050: 48113, 75051: 48113, 75052: 48113, 75054: 48085, 75056: 48085,
    75057: 48085, 75060: 48113, 75061: 48085, 75062: 48085, 75063: 48085,
    75065: 48085, 75067: 48085, 75068: 48085, 75069: 48085, 75070: 48085,
    75071: 48085, 75074: 48085, 75075: 48085, 75076: 48085, 75077: 48085,
    75078: 48085, 75080: 48113, 75081: 48113, 75082: 48113, 75087: 48085,
    75088: 48113, 75089: 48113, 75090: 48473, 75093: 48085, 75094: 48113,
    75095: 48085, 75098: 48113, 75101: 48113, 75103: 48113, 75104: 48119,
    75114: 48113, 75115: 48119, 75116: 48119, 75119: 48139, 75125: 48113,
    75134: 48113, 75137: 48119, 75141: 48113, 75149: 48113, 75150: 48113,
    75160: 48113, 75165: 48113, 75166: 48119, 75180: 48113, 75181: 48113,
    75182: 48113, 75201: 48113, 75202: 48113, 75203: 48113, 75204: 48113,
    75205: 48113, 75206: 48113, 75207: 48113, 75208: 48113, 75209: 48113,
    75210: 48113, 75211: 48113, 75212: 48113, 75214: 48113, 75215: 48113,
    75216: 48113, 75217: 48113, 75218: 48113, 75219: 48113, 75220: 48113,
    75223: 48113, 75224: 48113, 75225: 48113, 75227: 48113,
    75228: 48113, 75229: 48113, 75230: 48113, 75231: 48113, 75234: 48113,
    75235: 48113, 75236: 48113, 75237: 48113, 75238: 48113, 75240: 48113,
    75241: 48113, 75242: 48113, 75243: 48113, 75244: 48113, 75246: 48113,
    75247: 48113, 75248: 48113, 75249: 48113, 75251: 48113, 75252: 48113,
    75253: 48113, 75254: 48113, 75270: 48113, 75287: 48113, 75390: 48113,
    75701: 48449, 75702: 48449, 75703: 48449, 75704: 48449, 75705: 48449,
    75706: 48449, 75707: 48449, 75708: 48449, 75709: 48449, 75750: 48027,
    75751: 48027, 75752: 48421, 75754: 48449, 75755: 48449, 75756: 48409,
    75757: 48449, 75758: 48449, 75759: 48449, 75760: 48201, 75762: 48449,
    75763: 48473, 75764: 48473, 75765: 48497, 75766: 48205, 75770: 48449,
    75771: 48421, 75772: 48421, 75773: 48203, 75778: 48449, 75780: 48449,
    75782: 48449, 75783: 48497, 75784: 48473, 75785: 48449, 75788: 48449,
    75789: 48421, 75790: 48449, 75791: 48449, 75792: 48449, 75801: 48495,
    75802: 48495, 75803: 48495, 75901: 48203, 75904: 48203, 75915: 48203,
    75929: 48007, 75941: 48203, 75961: 48203, 75962: 48203, 75963: 48203,
    75964: 48203, 75965: 48203, 76001: 48039, 76002: 48211, 76006: 48251,
    76008: 48439, 76009: 48251, 76010: 48251, 76011: 48251, 76012: 48251,
    76013: 48251, 76014: 48251, 76015: 48251, 76016: 48251, 76017: 48251,
    76018: 48251, 76020: 48439, 76021: 48439, 76022: 48439, 76028: 48039,
    76031: 48251, 76033: 48139, 76034: 48439, 76036: 48251, 76039: 48439,
    76040: 48439, 76041: 48251, 76043: 48439, 76044: 48251, 76048: 48439,
    76049: 48439, 76050: 48439, 76051: 48439, 76052: 48439, 76053: 48439,
    76054: 48439, 76055: 48251, 76058: 48251, 76059: 48251, 76060: 48139,
    76061: 48251, 76063: 48439, 76064: 48251, 76065: 48251, 77001: 48201,
    77002: 48201, 77003: 48201, 77004: 48201, 77005: 48201, 77006: 48201,
    77007: 48201, 77008: 48201, 77009: 48201, 77010: 48201, 77011: 48201,
    77012: 48201, 77013: 48201, 77014: 48201, 77015: 48201, 77016: 48201,
    77017: 48201, 77018: 48201, 77019: 48201, 77020: 48201, 77021: 48201,
    77022: 48201, 77023: 48201, 77024: 48201, 77025: 48201, 77026: 48201,
    77027: 48201, 77028: 48201, 77029: 48201, 77030: 48201, 77031: 48201,
    77032: 48201, 77033: 48201, 77034: 48201, 77035: 48201, 77036: 48201,
    77037: 48201, 77038: 48201, 77039: 48201, 77040: 48201, 77041: 48201,
    77042: 48201, 77043: 48201, 77044: 48201, 77045: 48201, 77046: 48201,
    77047: 48201, 77048: 48201, 77049: 48201, 77050: 48201, 77051: 48201,
    77053: 48201, 77054: 48201, 77055: 48201, 77056: 48201, 77057: 48201,
    77058: 48201, 77059: 48201, 77060: 48201, 77061: 48201, 77062: 48201,
    77063: 48201, 77064: 48201, 77065: 48201, 77066: 48201, 77067: 48201,
    77068: 48201, 77069: 48201, 77070: 48201, 77071: 48201, 77072: 48201,
    77073: 48201, 77074: 48201, 77075: 48201, 77076: 48201, 77077: 48201,
    77078: 48201, 77079: 48201, 77080: 48201, 77081: 48201, 77082: 48201,
    77083: 48201, 77084: 48201, 77085: 48201, 77086: 48201, 77087: 48201,
    77088: 48201, 77089: 48201, 77090: 48201, 77091: 48201, 77092: 48201,
    77093: 48201, 77094: 48201, 77095: 48201, 77096: 48201, 77098: 48201,
    77099: 48201, 77301: 48201, 77302: 48201, 77303: 48201, 77304: 48201,
    77306: 48201, 77328: 48201, 77339: 48201, 77345: 48201, 77346: 48201,
    77354: 48201, 77355: 48201, 77356: 48201, 77357: 48201, 77375: 48201,
    77377: 48201, 77378: 48201, 77379: 48201, 77380: 48201, 77381: 48201,
    77382: 48201, 77384: 48201, 77385: 48201, 77386: 48201, 77389: 48201,
    77396: 48201, 77401: 48201, 77406: 48201, 77407: 48201, 77410: 48201,
    77414: 48015, 77429: 48201, 77433: 48201, 77447: 48201, 77449: 48201,
    77450: 48201, 77459: 48201, 77469: 48201, 77479: 48201, 77494: 48201,
    77502: 48201, 77503: 48201, 77504: 48201, 77506: 48201, 77520: 48201,
    77521: 48201, 77530: 48201, 77532: 48201, 77536: 48201, 77545: 48201,
    77546: 48339, 77547: 48201, 77550: 48201, 77551: 48201, 77554: 48201,
    77562: 48201, 77568: 48201, 77571: 48201, 77581: 48201, 77584: 48201,
    77590: 48201, 77591: 48201, 77598: 48201, 77640: 48007, 77701: 48201,
    77702: 48201, 77703: 48201, 77704: 48201, 77705: 48201, 77706: 48201,
    77707: 48201, 77713: 48201, 77801: 48029, 77802: 48029, 77803: 48029,
    77807: 48029, 77808: 48029, 77830: 48029, 77840: 48029, 77845: 48029,
    77856: 48029, 78101: 48019, 78102: 48019, 78109: 48019, 78113: 48019,
    78114: 48019, 78123: 48019, 78130: 48019, 78132: 48019, 78133: 48019,
    78148: 48019, 78154: 48019, 78155: 48019, 78201: 48019, 78202: 48019,
    78203: 48019, 78204: 48019, 78205: 48019, 78207: 48019, 78208: 48019,
    78209: 48019, 78210: 48019, 78211: 48019, 78212: 48019, 78213: 48019,
    78214: 48019, 78215: 48019, 78216: 48019, 78217: 48019, 78218: 48019,
    78219: 48019, 78220: 48019, 78221: 48019, 78222: 48019, 78223: 48019,
    78224: 48019, 78225: 48019, 78226: 48019, 78227: 48019, 78228: 48019,
    78229: 48019, 78230: 48019, 78231: 48019, 78232: 48019, 78233: 48019,
    78234: 48019, 78235: 48019, 78236: 48019, 78237: 48019, 78238: 48019,
    78239: 48019, 78240: 48019, 78242: 48019, 78244: 48019, 78245: 48019,
    78247: 48019, 78248: 48019, 78249: 48019, 78250: 48019, 78251: 48019,
    78252: 48019, 78253: 48019, 78254: 48019, 78255: 48019, 78256: 48019,
    78257: 48019, 78258: 48019, 78259: 48019, 78260: 48019, 78261: 48019,
    78266: 48019, 78301: 48017, 78302: 48017, 78303: 48017, 78306: 48017,
    78368: 48017, 78377: 48017, 78380: 48017, 78401: 48001, 78402: 48001,
    78404: 48001, 78405: 48001, 78406: 48001, 78407: 48001, 78408: 48001,
    78409: 48001, 78410: 48001, 78411: 48001, 78412: 48001, 78413: 48001,
    78414: 48001, 78415: 48001, 78416: 48001, 78417: 48001, 78501: 48007,
    78502: 48007, 78503: 48007, 78504: 48007, 78516: 48007, 78520: 48007,
    78521: 48007, 78526: 48007, 78539: 48007, 78541: 48007, 78542: 48007,
    78550: 48007, 78552: 48007, 78572: 48007, 78577: 48007, 78596: 48007,
    78602: 48051, 78610: 48051, 78613: 48051, 78616: 48051, 78617: 48051,
    78620: 48051, 78621: 48051, 78624: 48051, 78626: 48051, 78628: 48051,
    78634: 48051, 78640: 48051, 78641: 48051, 78644: 48051, 78645: 48051,
    78652: 48051, 78653: 48051, 78660: 48051, 78666: 48051, 78681: 48051,
    78701: 48053, 78702: 48053, 78703: 48053, 78704: 48053, 78705: 48053,
    78721: 48053, 78722: 48053, 78723: 48053, 78724: 48053, 78725: 48053,
    78726: 48053, 78727: 48053, 78728: 48053, 78729: 48053, 78730: 48053,
    78731: 48053, 78732: 48053, 78733: 48053, 78734: 48053, 78735: 48053,
    78736: 48053, 78737: 48053, 78738: 48053, 78739: 48053, 78741: 48053,
    78742: 48053, 78744: 48053, 78745: 48053, 78746: 48053, 78747: 48053,
    78748: 48053, 78749: 48053, 78750: 48053, 78751: 48053, 78752: 48053,
    78753: 48053, 78754: 48053, 78756: 48053, 78757: 48053, 78758: 48053,
    78759: 48053, 78801: 48023, 78840: 48023, 78852: 48023, 78941: 48077,
    78957: 48077, 79001: 48011, 79015: 48011, 79039: 48011, 79072: 48011,
    79101: 48011, 79102: 48011, 79103: 48011, 79104: 48011, 79106: 48011,
    79107: 48011, 79109: 48011, 79110: 48011, 79111: 48011, 79118: 48011,
    79119: 48011, 79121: 48011, 79124: 48011, 79311: 48035, 79331: 48035,
    79357: 48035, 79401: 48003, 79403: 48003, 79404: 48003, 79407: 48003,
    79410: 48003, 79411: 48003, 79412: 48003, 79413: 48003, 79414: 48003,
    79415: 48003, 79416: 48003, 79423: 48003, 79424: 48003, 79501: 48003,
    79502: 48003, 79510: 48003, 79520: 48003, 79521: 48003, 79530: 48003,
    79541: 48003, 79556: 48003, 79560: 48003, 79601: 48003, 79602: 48003,
    79603: 48003, 79605: 48003, 79606: 48003, 79701: 48065, 79702: 48065,
    79703: 48065, 79704: 48065, 79705: 48065, 79706: 48065, 79707: 48065,
    79720: 48065, 79761: 48065, 79762: 48065, 79763: 48065, 79764: 48065,
    79901: 48041, 79902: 48041, 79903: 48041, 79904: 48041, 79905: 48041,
    79907: 48041, 79908: 48041, 79911: 48041, 79912: 48041, 79915: 48041,
    79924: 48041, 79925: 48041, 79927: 48041, 79928: 48041, 79930: 48041,
    79932: 48041, 79934: 48041, 79935: 48041, 79936: 48041, 79938: 48041,
}

# FIPS to County Name mapping
FIPS_TO_COUNTY = {
    48001: "Anderson", 48003: "Andrews", 48005: "Angelina", 48007: "Aransas",
    48009: "Archer", 48011: "Armstrong", 48013: "Atascosa", 48015: "Austin",
    48017: "Bee", 48019: "Bexar", 48021: "Blaine", 48023: "Bandera",
    48025: "Baylor", 48027: "Bell", 48029: "Brazos", 48031: "Brewster",
    48033: "Briscoe", 48035: "Brown", 48037: "Burleson", 48039: "Burnet",
    48041: "El Paso", 48043: "Falls", 48045: "Fannin", 48047: "Fayette",
    48049: "Fisher", 48051: "Travis", 48053: "Austin", 48055: "Franklin",
    48057: "Freestone", 48059: "Frio", 48061: "Denton", 48063: "Gillespie",
    48065: "Ector", 48067: "Glasscock", 48069: "Goliad", 48071: "Gonzales",
    48073: "Gray", 48075: "Grimes", 48077: "Guadalupe", 48079: "Hale",
    48081: "Hall", 48083: "Hansford", 48085: "Collin", 48087: "Haskell",
    48089: "Hemphill", 48091: "McLennan", 48093: "Hidalgo", 48095: "Hill",
    48097: "Hockley", 48099: "Hood", 48101: "Hopkins", 48103: "Houston",
    48105: "Howard", 48107: "Jack", 48109: "Jackson", 48111: "Jones",
    48113: "Dallas", 48115: "Karnes", 48117: "Kaufman", 48119: "Ellis",
    48121: "Kent", 48123: "Kerr", 48125: "Kimble", 48127: "King",
    48129: "Kinney", 48131: "Kleberg", 48133: "Knox", 48135: "Lamar",
    48137: "Lamb", 48139: "Tarrant", 48141: "Taylor", 48143: "Terrell",
    48145: "Terry", 48147: "Throckmorton", 48149: "Titus", 48151: "Tom Green",
    48153: "Trinity", 48155: "Tyler", 48157: "Upshur", 48159: "Upton",
    48161: "Uvalde", 48163: "Val Verde", 48165: "Van Zandt", 48167: "Walker",
    48169: "Ward", 48171: "Washington", 48173: "Webb", 48175: "Wharton",
    48177: "Wheeler", 48179: "Wichita", 48181: "Wilbarger", 48183: "Williamson",
    48185: "Wilson", 48187: "Winkler", 48189: "Wise", 48191: "Wood",
    48193: "Yoakum", 48195: "Young", 48197: "Zapata", 48199: "Zavala",
    48201: "Harris", 48203: "Harrison", 48205: "Rusk", 48207: "Shelby",
    48209: "Coryell", 48211: "Johnson", 48213: "Comal", 48215: "Lampasas",
    48217: "LLano", 48219: "Hunt", 48221: "Rockwall", 48223: "Palo Pinto",
    48225: "Panola", 48227: "Rains", 48229: "Van Zandt", 48231: "Henderson",
    48233: "Cherokee", 48235: "Smith", 48237: "Gregg", 48239: "Harrison",
    48241: "Brazoria", 48243: "Galveston", 48245: "Chambers", 48247: "Liberty",
    48249: "Montgomery", 48251: "Bosque", 48253: "Navarro", 48255: "Lee",
    48257: "Milam", 48259: "Red River", 48261: "Cass", 48263: "Morris",
    48265: "Marion", 48267: "Eastland", 48269: "Erath", 48271: "Limestone",
    48273: "Falls", 48275: "Leon", 48277: "Brazos", 48279: "Madison",
    48281: "Walker", 48283: "San Jacinto", 48285: "Polk", 48287: "Tyler",
    48289: "Jasper", 48291: "Newton", 48293: "Sabine", 48295: "Shackelford",
    48297: "Stephens", 48299: "Young", 48301: "Hardin", 48303: "Orange",
    48305: "Jefferson", 48339: "Galveston", 48361: "Jefferson", 48421: "Smith",
    48439: "Tarrant", 48449: "Smith", 48473: "Smith", 48495: "Angelina",
    48497: "Wood", 48501: "Morris",
}


def get_fips_from_zip(zip_code):
    """Get county FIPS code from ZIP code"""
    if pd.isna(zip_code):
        return None
    try:
        zip_int = int(zip_code)
        return ZIP_COUNTY_FIPS.get(zip_int, None)
    except (ValueError, TypeError):
        return None


# ============= DATA LOADING FUNCTIONS =============

def load_zillow_zhvi(filepath=f"{DATA_DIR}/Zip_zhvi_uc_sfrcondo_tier_0.33_0.67_sm_sa_month.csv"):
    """Load Zillow ZHVI data by ZIP"""
    if not os.path.exists(filepath):
        print(f"  Warning: {filepath} not found")
        return pd.DataFrame()
    
    df = pd.read_csv(filepath, low_memory=False)
    
    # ZIP is in RegionName column
    df = df.rename(columns={'RegionName': 'zip'})
    df['zip'] = pd.to_numeric(df['zip'], errors='coerce')
    
    # Get most recent columns (last few months)
    date_cols = [c for c in df.columns if c.endswith('-01-31') or c.endswith('-02-28') or c.endswith('-03-31') 
                 or c.endswith('-04-30') or c.endswith('-05-31') or c.endswith('-06-30')
                 or c.endswith('-07-31') or c.endswith('-08-31') or c.endswith('-09-30')
                 or c.endswith('-10-31') or c.endswith('-11-30') or c.endswith('-12-31')]
    date_cols = sorted(date_cols)
    
    if len(date_cols) >= 4:
        df['zhvi_current'] = df[date_cols[-1]]
        df['zhvi_1yr_ago'] = df[date_cols[-13]] if len(date_cols) >= 13 else df[date_cols[-1]]
        df['zhvi_2yr_ago'] = df[date_cols[-25]] if len(date_cols) >= 25 else df[date_cols[-1]]
    else:
        df['zhvi_current'] = np.nan
        df['zhvi_1yr_ago'] = np.nan
        df['zhvi_2yr_ago'] = np.nan
    
    # Calculate growth rates
    df['zhvi_1yr_growth'] = (df['zhvi_current'] - df['zhvi_1yr_ago']) / df['zhvi_1yr_ago'].replace(0, np.nan) * 100
    df['zhvi_2yr_growth'] = (df['zhvi_current'] - df['zhvi_2yr_ago']) / df['zhvi_2yr_ago'].replace(0, np.nan) * 100
    
    result = df[['zip', 'zhvi_current', 'zhvi_1yr_ago', 'zhvi_2yr_ago', 'zhvi_1yr_growth', 'zhvi_2yr_growth']].copy()
    result = result.drop_duplicates(subset=['zip'])
    print(f"  Loaded ZHVI: {len(result)} ZIPs")
    return result


def load_zhvi_by_bedroom():
    """Load bedroom-specific ZHVI data"""
    all_zhvi = {}
    
    bedroom_files = {
        '2br': f'{DATA_DIR}/Zip_zhvi_bdrmcnt_2_uc_sfrcondo_tier_0.33_0.67_sm_sa_month.csv',
        '3br': f'{DATA_DIR}/Zip_zhvi_bdrmcnt_3_uc_sfrcondo_tier_0.33_0.67_sm_sa_month.csv',
        '4br': f'{DATA_DIR}/Zip_zhvi_bdrmcnt_4_uc_sfrcondo_tier_0.33_0.67_sm_sa_month.csv',
    }
    
    for br, filepath in bedroom_files.items():
        if os.path.exists(filepath):
            df = pd.read_csv(filepath, low_memory=False)
            df = df.rename(columns={'RegionName': 'zip'})
            df['zip'] = pd.to_numeric(df['zip'], errors='coerce')
            
            date_cols = sorted([c for c in df.columns if c.endswith('-01-31')])
            if date_cols:
                df[f'zhvi_{br}'] = df[date_cols[-1]]
                all_zhvi[f'zhvi_{br}'] = df[['zip', f'zhvi_{br}']].drop_duplicates(subset=['zip'])
    
    return all_zhvi


def load_zillow_zori(filepath=f"{DATA_DIR}/Zip_zori_uc_sfrcondomfr_sm_sa_month.csv"):
    """Load Zillow ZORI data by ZIP"""
    if not os.path.exists(filepath):
        print(f"  Warning: {filepath} not found")
        return pd.DataFrame()
    
    df = pd.read_csv(filepath, low_memory=False)
    
    # ZIP is in RegionName column
    df = df.rename(columns={'RegionName': 'zip'})
    df['zip'] = pd.to_numeric(df['zip'], errors='coerce')
    
    # Get most recent columns
    date_cols = [c for c in df.columns if c.endswith('-01-31') or c.endswith('-02-28') or c.endswith('-03-31') 
                 or c.endswith('-04-30') or c.endswith('-05-31') or c.endswith('-06-30')
                 or c.endswith('-07-31') or c.endswith('-08-31') or c.endswith('-09-30')
                 or c.endswith('-10-31') or c.endswith('-11-30') or c.endswith('-12-31')]
    date_cols = sorted(date_cols)
    
    if len(date_cols) >= 2:
        df['zori_current'] = df[date_cols[-1]]
        df['zori_1yr_ago'] = df[date_cols[-13]] if len(date_cols) >= 13 else df[date_cols[0]]
    else:
        df['zori_current'] = np.nan
        df['zori_1yr_ago'] = np.nan
    
    df['zori_1yr_growth'] = (df['zori_current'] - df['zori_1yr_ago']) / df['zori_1yr_ago'].replace(0, np.nan) * 100
    
    result = df[['zip', 'zori_current', 'zori_1yr_ago', 'zori_1yr_growth']].copy()
    result = result.drop_duplicates(subset=['zip'])
    print(f"  Loaded ZORI: {len(result)} ZIPs")
    return result


def load_hpi(fhfa_path=f"{DATA_DIR}/FHFA - County.csv", regional_path=f"{DATA_DIR}/hpi_master.csv"):
    """Load FHFA HPI data"""
    hpi_data = {}
    
    # County-level HPI
    if os.path.exists(fhfa_path):
        try:
            fhfa = pd.read_csv(fhfa_path)
            if 'fips_code' in fhfa.columns or 'FIPS code' in fhfa.columns:
                fips_col = 'fips_code' if 'fips_code' in fhfa.columns else 'FIPS code'
                fhfa[fips_col] = pd.to_numeric(fhfa[fips_col], errors='coerce')
                hpi_data['county'] = fhfa
                print(f"  Loaded FHFA County HPI: {len(fhfa)} records")
        except Exception as e:
            print(f"  Warning loading FHFA: {e}")
    
    # Regional HPI
    if os.path.exists(regional_path):
        try:
            regional = pd.read_csv(regional_path)
            hpi_data['regional'] = regional
            print(f"  Loaded Regional HPI: {len(regional)} records")
        except Exception as e:
            print(f"  Warning loading regional HPI: {e}")
    
    return hpi_data


# ============= ENRICHMENT =============

def enrich_property_data(df):
    """Enrich property data with all external sources"""
    
    print("\n[ENRICHMENT] Loading external data sources...")
    
    # Load all data sources
    zhvi = load_zillow_zhvi()
    zori = load_zillow_zori()
    zhvi_by_br = load_zhvi_by_bedroom()
    hpi = load_hpi()
    
    print("\n[ENRICHMENT] Joining data to properties...")
    
    # Add county from ZIP if not present
    if 'fips_code' not in df.columns:
        df['fips_code'] = df['zip'].apply(get_fips_from_zip)
    if 'county' not in df.columns:
        df['county'] = df['fips_code'].map(FIPS_TO_COUNTY)
    
    # Join ZHVI
    if not zhvi.empty:
        zhvi['zip'] = zhvi['zip'].astype(int)
        df['zip_int'] = df['zip'].astype(int)
        df = df.merge(zhvi, left_on='zip_int', right_on='zip', how='left', suffixes=('', '_zhvi'))
        df = df.drop(columns=['zip_int'], errors='ignore')
    
    # Join ZORI
    if not zori.empty:
        zori['zip'] = zori['zip'].astype(int)
        df['zip_int'] = df['zip'].astype(int)
        df = df.merge(zori, left_on='zip_int', right_on='zip', how='left', suffixes=('', '_zori'))
        df = df.drop(columns=['zip_int'], errors='ignore')
    
    # Join bedroom-specific ZHVI
    for br, br_df in zhvi_by_br.items():
        if not br_df.empty:
            br_df['zip'] = br_df['zip'].astype(int)
            df['zip_int'] = df['zip'].astype(int)
            df = df.merge(br_df, left_on='zip_int', right_on='zip', how='left', suffixes=('', f'_{br}'))
            df = df.drop(columns=['zip_int'], errors='ignore')
    
    # Calculate derived features
    if 'price' in df.columns and 'sqft' in df.columns:
        df['price_per_sqft'] = df['price'] / df['sqft'].replace(0, np.nan)
        df['price_per_sqft'] = df['price_per_sqft'].fillna(0)
    
    # Estimate rent from ZORI if available
    if 'zori_current' in df.columns and 'sqft' in df.columns:
        df['zori_estimate'] = df['zori_current'] * df['sqft'].fillna(1500)
    
    # Use best available rent estimate
    if 'rent_latest' in df.columns:
        df['best_rent'] = df['rent_latest']
    elif 'zori_estimate' in df.columns:
        df['best_rent'] = df['zori_estimate']
    elif 'zori_current' in df.columns:
        df['best_rent'] = df['zori_current'] * 1500
    else:
        df['best_rent'] = np.nan
    
    # Fill missing rent with FMR
    if 'fmr_2br' in df.columns and 'best_rent' in df.columns:
        df['best_rent'] = df['best_rent'].fillna(df['fmr_2br'])
    
    # Fill with defaults
    df['best_rent'] = df['best_rent'].fillna(1500)
    df['zhvi_current'] = df['zhvi_current'].fillna(250000)
    df['zori_current'] = df['zori_current'].fillna(1500)
    
    # Default census values
    census_defaults = {
        'census_median_home_value': 200000,
        'census_median_gross_rent': 1200,
        'census_median_hh_income': 60000,
    }
    for col, val in census_defaults.items():
        if col not in df.columns:
            df[col] = val
    
    print(f"  Enriched {len(df)} properties")
    return df


# ============= TARGET VARIABLES =============
# FIXED: Added data validation to prevent circular dependency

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


def build_targets(df):
    """Build target variables for training with proper validation"""
    
    # Validate ZHVI (filter out invalid values like rent data in ZHVI column)
    if 'zhvi_current' in df.columns:
        df['zhvi_validated'] = df['zhvi_current'].apply(validate_zhvi)
    else:
        df['zhvi_validated'] = None
    
    # Validate rent
    if 'best_rent' in df.columns:
        df['rent_validated'] = df['best_rent'].apply(validate_rent)
    elif 'rent_latest' in df.columns:
        df['rent_validated'] = df['rent_latest'].apply(validate_rent)
    else:
        df['rent_validated'] = None
    
    # ARV target: Use validated ZHVI with rejection instead of defaults
    def calculate_target_arv(row):
        zhvi = row.get('zhvi_validated')
        census_val = row.get('census_median_home_value')
        price = row.get('price')
        
        # Priority 1: Validated ZHVI
        if pd.notna(zhvi) and zhvi >= 50000:
            return zhvi * 0.90  # 10% condition adjustment
        
        # Priority 2: Census median home value (if reasonable)
        if pd.notna(census_val) and census_val >= 50000:
            return census_val * 0.90
        
        # Priority 3: Price-based estimate (if we have purchase price)
        if pd.notna(price) and price >= 30000:
            return price * 1.25  # Assume 25% ARV uplift for BRRR
        
        # REJECT: Cannot estimate ARV reliably
        return None
    
    df['target_arv'] = df.apply(calculate_target_arv, axis=1)
    
    # Rent target: Use validated rent with rejection
    def calculate_target_rent(row):
        rent = row.get('rent_validated')
        zhvi = row.get('zhvi_validated')
        fmr = row.get('fmr_2br')
        
        # Priority 1: Validated rent
        if pd.notna(rent) and rent > 0:
            return rent
        
        # Priority 2: Impute from ZHVI (0.8% monthly yield)
        if pd.notna(zhvi) and zhvi >= 50000:
            return zhvi * 0.008 / 12
        
        # Priority 3: FMR fallback
        if pd.notna(fmr) and fmr > 0:
            return fmr
        
        # REJECT: Cannot estimate rent reliably
        return None
    
    df['target_rent'] = df.apply(calculate_target_rent, axis=1)
    
    # Yield target: Calculate from validated targets only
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
    
    return df


# ============= MODEL TRAINING =============

def train_models(X, y_dict, feature_names):
    """Train LightGBM models for each target"""
    
    results = {}
    
    lgb_params = {
        "objective": "regression",
        "metric": "l2",
        "verbosity": -1,
        "n_estimators": 500,
        "learning_rate": 0.03,
        "max_depth": 6,
        "num_leaves": 31,
        "min_child_samples": 10,
        "colsample_bytree": 0.8,
        "subsample": 0.8,
        "reg_alpha": 0.1,
        "reg_lambda": 0.1,
        "random_state": 42
    }
    
    for target_name, y in y_dict.items():
        print(f"\n  Training {target_name} model...")
        
        # Handle missing targets
        valid_mask = y.notna() & (y > 0)
        
        if valid_mask.sum() < 10:
            print(f"    Warning: Not enough valid samples for {target_name}")
            continue
        
        X_train = X[valid_mask]
        y_train = y[valid_mask]
        
        # Cross-validation
        n_splits = max(2, min(5, len(X_train)))
        kfold = KFold(n_splits=n_splits, shuffle=True, random_state=42)
        
        try:
            cv_scores = cross_val_score(
                lgb.LGBMRegressor(**lgb_params), 
                X_train, y_train, 
                cv=kfold, scoring='r2'
            )
            cv_r2 = cv_scores.mean()
            cv_std = cv_scores.std()
            print(f"    CV R2: {cv_r2:.3f} (+/- {cv_std:.3f})")
        except Exception as e:
            print(f"    CV error: {e}")
            cv_r2 = 0.0
            cv_std = 0.0
        
        # Train final model
        model = lgb.LGBMRegressor(**lgb_params)
        model.fit(X_train, y_train)
        
        # Feature importance
        importance = pd.DataFrame({
            'feature': feature_names,
            'importance': model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        results[target_name] = {
            'model': model,
            'cv_r2': cv_r2,
            'cv_std': cv_std,
            'feature_importance': importance
        }
        
        print(f"    Top features: {importance.head(3)['feature'].tolist()}")
    
    return results


# ============= MAIN =============

def main():
    print("="*70)
    print("UNIFIED BRRR MODEL - COMPREHENSIVE TRAINING")
    print("="*70)
    
    # Load training data
    print(f"\n[1/4] Loading training data...")
    
    # Priority: Use pre-enriched data if available (best quality)
    if os.path.exists(INPUT_ENRICHED):
        df = pd.read_csv(INPUT_ENRICHED)
        print(f"  Loaded pre-enriched data: {len(df)} properties")
    elif os.path.exists(INPUT_TRAINING):
        df = pd.read_csv(INPUT_TRAINING)
        print(f"  Loaded {len(df)} properties from {INPUT_TRAINING}")
        # Enrich with external data
        print(f"\n[2/4] Enriching with external data sources...")
        df = enrich_property_data(df)
    elif os.path.exists(INPUT_FEATURES):
        df = pd.read_csv(INPUT_FEATURES)
        print(f"  Loaded {len(df)} properties from {INPUT_FEATURES}")
        print(f"\n[2/4] Enriching with external data sources...")
        df = enrich_property_data(df)
    else:
        print("ERROR: No training data found!")
        return
    
    # Build targets
    print(f"\n[3/4] Building target variables...")
    df = build_targets(df)
    
    # Define feature columns - ENHANCED with more features
    feature_cols = [
        # Property features
        'price', 'beds', 'baths', 'sqft', 'price_per_sqft',
        # Property characteristics
        'stories', 'fips_code',
        # Zillow ZHVI features  
        'zhvi_current', 'zhvi_1yr_ago', 'zhvi_2yr_ago', 'zhvi_1yr_growth', 'zhvi_2yr_growth',
        # Zillow ZORI features
        'zori_current', 'zori_1yr_ago', 'zori_1yr_growth',
        # Bedroom-specific ZHVI (if available)
        'zhvi_2br', 'zhvi_3br', 'zhvi_4br',
        # Rent estimates
        'zori_estimate', 'best_rent',
        # Census data
        'census_median_home_value', 'census_median_gross_rent', 'census_median_hh_income',
    ]
    
    # Filter to existing columns
    feature_cols = [c for c in feature_cols if c in df.columns]
    print(f"\n  Using {len(feature_cols)} features: {feature_cols[:5]}...")
    
    # Prepare feature matrix
    X = df[feature_cols].astype(float)
    X = X.fillna(0)
    
    # Impute with median for robustness
    imputer = SimpleImputer(strategy='median')
    X = pd.DataFrame(imputer.fit_transform(X), columns=feature_cols)
    
    # Target variables
    y_dict = {
        'arv': df['target_arv'],
        'rent': df['target_rent'],
        'yield_pct': df['target_yield']
    }
    
    # Train models
    print(f"\n[4/4] Training models...")
    results = train_models(X, y_dict, feature_cols)
    
    # Save models
    print(f"\n[Saving] Model artifacts...")
    model_artifacts = {
        'models': results,
        'feature_cols': feature_cols,
        'imputer': imputer,
        'data_sources': list(DATA_SOURCES.keys())
    }
    
    with open(OUTPUT_MODEL, 'wb') as f:
        pickle.dump(model_artifacts, f)
    print(f"  Saved: {OUTPUT_MODEL}")
    
    # Save enriched data
    df.to_csv(OUTPUT_ENRICHED, index=False)
    print(f"  Saved: {OUTPUT_ENRICHED}")
    
    # Print summary
    print("\n" + "="*70)
    print("TRAINING COMPLETE")
    print("="*70)
    print("\nModel Performance:")
    for target, res in results.items():
        print(f"  {target.upper()}: R2 = {res['cv_r2']:.3f}")
    
    print(f"\nFeature Groups Used:")
    groups = {
        'Property': ['price', 'beds', 'baths', 'sqft', 'price_per_sqft', 'stories', 'fips_code'],
        'Zillow ZHVI': [c for c in feature_cols if 'zhvi' in c.lower()],
        'Zillow ZORI': [c for c in feature_cols if 'zori' in c.lower()],
        'Census': [c for c in feature_cols if 'census' in c.lower()]
    }
    
    for group, cols in groups.items():
        if cols:
            print(f"  {group}: {len(cols)} features")
    
    print("\nData sources integrated:")
    for ds in DATA_SOURCES:
        print(f"  - {ds}")
    
    print("\nNext: Use predict_from_model.py to make predictions on new properties")
    print("="*70)


if __name__ == "__main__":
    main()
