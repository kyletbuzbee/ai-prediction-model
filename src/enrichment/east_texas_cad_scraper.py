"""
East Texas CAD Scraper - Extended Edition
-----------------------------------------
Scrapes property assessment data from 10 East Texas County Appraisal Districts.
Extracts building/land values and calculates Year-Over-Year (YoY) depreciation to identify distress.

Dependencies: selenium, beautifulsoup4, pandas, webdriver-manager
Usage: python east_texas_cad_scraper.py
"""

import json
import time
import random
import logging
import re
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, Optional, List

import pandas as pd
from bs4 import BeautifulSoup
from selenium import webdriver
from selenium.webdriver.chrome.service import Service as ChromeService
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from selenium.common.exceptions import TimeoutException, NoSuchElementException, WebDriverException
from webdriver_manager.chrome import ChromeDriverManager

# ==========================================
# CONFIGURATION
# ==========================================
LOG_FILE = "cad_scraper.log"
OUTPUT_FILE = "cad_enriched_data.json"
INPUT_FILE = "deal_outcomes_tracker.json"

# Expanded East Texas CAD URLs (Verified Base Domains)
URLS = {
    "smith": "https://esearch.smithcad.org",
    "gregg": "https://esearch.gcad.org",
    "rusk": "https://esearch.ruskcad.org",
    "cherokee": "https://esearch.cherokeecad.com",
    "upshur": "https://esearch.upshur-cad.org", 
    "wood": "https://esearch.woodcad.net",  # Note: .net, not .org
    "harrison": "https://esearch.harrisoncad.net",
    "henderson": "https://esearch.henderson-cad.org", # Note: hyphenated
    "van zandt": "https://esearch.vzcad.org",
    "panola": "https://esearch.panolacad.org",
    "camp": "https://esearch.campcad.org"
}

# Setup Logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(LOG_FILE),
        logging.StreamHandler()
    ]
)

class EastTexasCADScraper:
    def __init__(self, headless: bool = True):
        self.options = Options()
        if headless:
            self.options.add_argument("--headless=new")
        self.options.add_argument("--disable-gpu")
        self.options.add_argument("--no-sandbox")
        self.options.add_argument("--window-size=1920,1080")
        self.options.add_argument("user-agent=Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/115.0.0.0 Safari/537.36")
        
        try:
            self.driver = webdriver.Chrome(
                service=ChromeService(ChromeDriverManager().install()),
                options=self.options
            )
        except Exception as e:
            logging.error(f"Failed to initialize Chrome Driver: {e}")
            raise

    def random_sleep(self, min_sec=2, max_sec=5):
        time.sleep(random.uniform(min_sec, max_sec))

    def _clean_value(self, val_str: str) -> float:
        if not val_str:
            return 0.0
        clean = re.sub(r'[^\d.]', '', str(val_str))
        try:
            return float(clean) if clean else 0.0
        except ValueError:
            return 0.0

    def scrape_property(self, address: str, county: str) -> Dict[str, Any]:
        county = county.lower().strip()
        
        # Fallback normalizations
        if "van" in county and "zandt" in county: county = "van zandt"
        
        if county not in URLS:
            logging.warning(f"County '{county}' not supported. Supported counties: {', '.join(URLS.keys())}")
            return {"error": f"Unsupported county: {county}"}

        url = URLS[county]
        data = {
            "scraped_date": datetime.now().isoformat(),
            "county": county,
            "address_searched": address,
            "property_id": None,
            "market_value": 0,
            "improvement_value": 0,
            "land_value": 0,
            "year_built": None,
            "prev_year_value": 0,
            "yoy_change_pct": 0,
            "distress_flag": False,
            "success": False
        }

        try:
            logging.info(f"Searching {county.upper()} for: {address}")
            self.driver.get(url)
            self.random_sleep(3, 6)

            # 1. SEARCH EXECUTION (Aggressive)
            try:
                search_box = None
                for attempt in range(3):
                    
                    # A. AGGRESSIVE DISCLAIMER CLICKER
                    try:
                        # Find buttons, links, or inputs with text/value "Agree", "Accept", or "I Agree"
                        agree_elements = self.driver.find_elements(By.XPATH, "//*[contains(text(), 'Agree') or contains(text(), 'Accept') or @value='I Agree' or @id='btAgree' or contains(@class, 'btn-primary')]")
                        for el in agree_elements:
                            if el.is_displayed() and ("agree" in el.text.lower() or "accept" in el.text.lower() or "search" in el.text.lower()):
                                try:
                                    el.click()
                                    logging.info("Clicked a disclaimer/agreement button.")
                                    self.random_sleep(1, 2)
                                except:
                                    pass # Element might be obscured, skip it
                    except:
                        pass

                    # B. Try to find the Search Input (Aggressive XPath)
                    try:
                        search_box = self.driver.find_element(By.XPATH, "//input[contains(@id, 'Search') or contains(@id, 'Keywords') or contains(@class, 'search') or @placeholder='Search...' or @type='text']")
                        if search_box.is_displayed():
                            break # Found it!
                    except NoSuchElementException:
                        # C. If no search box, look for navigation links
                        try:
                            logging.info(f"Search box not found on attempt {attempt+1}. Looking for navigation link...")
                            nav_link = self.driver.find_element(By.XPATH, "//a[contains(text(), 'Property Search') or contains(text(), 'Search Properties') or contains(@href, 'Property/Search')]")
                            nav_link.click()
                            self.random_sleep(2, 4)
                        except NoSuchElementException:
                            pass
                
                if not search_box:
                    raise TimeoutException("Could not locate search box after navigation attempts.")

                # D. Perform the Search
                search_box.clear()
                search_box.send_keys(address)
                self.random_sleep(1, 2)
                
                # Submit via Enter key
                search_box.submit()
                
            except TimeoutException:
                logging.error(f"Could not find search bar on {url}. Taking screenshot.")
                self.driver.save_screenshot(f"error_{county}.png")
                return data

            self.random_sleep(3, 5)

            # 2. HANDLE RESULTS LIST
            try:
                results_link = self.driver.find_elements(By.XPATH, "//a[contains(@href, 'Property/View') or contains(text(), 'View Details')]")
                if results_link:
                    logging.info("Multiple results found. Clicking first match.")
                    results_link[0].click()
                    self.random_sleep(3, 5)
                elif "No Records Found" in self.driver.page_source:
                    logging.warning(f"No records found for {address}")
                    data["error"] = "No records found"
                    return data
            except Exception:
                pass

            # 3. EXTRACT DETAILS
            soup = BeautifulSoup(self.driver.page_source, 'html.parser')
            
            pid_tag = soup.find(string=re.compile(r"Property ID:|Account Number:"))
            if pid_tag:
                data["property_id"] = pid_tag.find_next().text.strip() if pid_tag.find_next() else "Unknown"

            imp_tag = soup.find(lambda tag: tag.name in ['td', 'span', 'div'] and "Improvement" in tag.text and "Value" in tag.text)
            if imp_tag:
                val_text = imp_tag.find_next(string=re.compile(r"[\d,]+")).strip()
                data["improvement_value"] = self._clean_value(val_text)

            land_tag = soup.find(lambda tag: tag.name in ['td', 'span', 'div'] and "Land" in tag.text and "Value" in tag.text and "Market" in tag.text)
            if land_tag:
                val_text = land_tag.find_next(string=re.compile(r"[\d,]+")).strip()
                data["land_value"] = self._clean_value(val_text)

            market_tag = soup.find(lambda tag: tag.name in ['td', 'span', 'div'] and "Total Market Value" in tag.text)
            if market_tag:
                val_text = market_tag.find_next(string=re.compile(r"[\d,]+")).strip()
                data["market_value"] = self._clean_value(val_text)
            
            yb_tag = soup.find(string=re.compile(r"Year Built"))
            if yb_tag:
                data["year_built"] = yb_tag.find_next().text.strip()

            # 4. HISTORY & DEPRECIATION CHECK
            history_table = soup.find("table", {"id": re.compile(r"History|Roll")})
            if history_table:
                rows = history_table.find_all("tr")
                if len(rows) > 2:
                    try:
                        cols = rows[2].find_all("td")
                        vals = [self._clean_value(c.text) for c in cols if "$" in c.text or c.text.replace(',', '').isdigit()]
                        if vals:
                            data["prev_year_value"] = max(vals)
                    except Exception as e:
                        logging.warning(f"Could not parse history: {e}")

            if data["prev_year_value"] > 0 and data["improvement_value"] > 0:
                current = data["market_value"]
                prev = data["prev_year_value"]
                
                change_pct = ((current - prev) / prev) * 100
                data["yoy_change_pct"] = round(change_pct, 2)

                if change_pct < -10:
                    data["distress_flag"] = True

            data["success"] = True
            logging.info(f"Successfully scraped {address}. Value: ${data['market_value']:,.2f}")
            return data

        except Exception as e:
            logging.error(f"Error scraping {address}: {e}")
            data["error"] = str(e)
            return data

        except Exception as e:
            logging.error(f"Error scraping {address}: {e}")
            data["error"] = str(e)
            return data

    def close(self):
        self.driver.quit()

# ==========================================
# MAIN EXECUTION (Updated for CSV)
# ==========================================
def main():
    scraper = EastTexasCADScraper(headless=False) # <--- CHANGE THIS
    
    # Let's use Sheet5 as our target list
    CSV_FILE = "BRRR Properties - Sheet5.csv"
    
    try:
        # Read the CSV file
        df = pd.read_csv(CSV_FILE)
        logging.info(f"Loaded {len(df)} properties from {CSV_FILE}")
    except FileNotFoundError:
        logging.error(f"Could not find {CSV_FILE}. Make sure it is in the same folder.")
        return

    enriched_results = []

    try:
        # Loop through the first 5 properties just to test it out (change to df.iterrows() for all)
        for index, row in df.head(5).iterrows():
            # Get the full address string from the CSV
            full_address = str(row['address'])
            
            # Skip empty rows
            if full_address == "nan" or not full_address.strip():
                continue

            # We need to extract the street address and city from "1401 Gay St, Longview, TX 75602"
            parts = full_address.split(',')
            if len(parts) >= 2:
                street_addr = parts[0].strip()
                city = parts[1].strip().lower()
            else:
                street_addr = full_address
                city = "unknown"

            # Infer County from City
            if "tyler" in city or "flint" in city or "bullard" in city: county = "smith"
            elif "longview" in city or "kilgore" in city or "gladewater" in city: county = "gregg"
            elif "canton" in city: county = "van zandt"
            elif "jacksonville" in city or "rusk" in city: county = "cherokee"
            elif "henderson" in city: county = "rusk"
            elif "marshall" in city: county = "harrison"
            elif "athens" in city: county = "henderson"
            elif "mineola" in city or "quitman" in city: county = "wood"
            else: county = "smith" # Default fallback

            # Scrape using just the street address part (CAD sites usually prefer just the street)
            result = scraper.scrape_property(street_addr, county)
            
            # Merge the scraping result with the original CSV row data
            enhanced_deal = {
                "original_address": full_address,
                "list_price": row['price'],
                **result
            }
            enriched_results.append(enhanced_deal)
            
            # Rate limit safeguard
            time.sleep(3) 
    
    except KeyboardInterrupt:
        logging.info("Scraping interrupted by user. Saving progress...")

    finally:
        scraper.close()

    # Save Results to the output file
    with open(OUTPUT_FILE, 'w') as f:
        json.dump(enriched_results, f, indent=2)
    
    logging.info(f"Done. Saved {len(enriched_results)} records to {OUTPUT_FILE}")

if __name__ == "__main__":
    main()