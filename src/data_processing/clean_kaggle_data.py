import pandas as pd
import re

def clean_realtor_kaggle_data(input_csv, output_csv):
    print(f"Loading raw data from {input_csv}...")
    try:
        df = pd.read_csv(input_csv)
    except FileNotFoundError:
        print(f"ERROR: Could not find '{input_csv}'. Make sure it is in your BRRR folder!")
        return
    
    print(f"Found {len(df)} raw rows. Extracting addresses from URLs...")
    
    # 1. Extract Address, City, and ZIP from the URL
    # Matches the pattern: detail/10410-Daw-Collins-Rd_Cleveland_TX_77328
    extracted = df['url'].str.extract(r'detail/(.*?)_([A-Za-z\-]+)_TX_(\d{5})')
    
    # Replace the hyphens with spaces for a clean address
    df['address'] = extracted[0].str.replace('-', ' ')
    df['city'] = extracted[1].str.replace('-', ' ')
    df['zip'] = extracted[2]
    
    # 2. Rename columns to match the BRRR pipeline schema
    df = df.rename(columns={
        'listPrice': 'price',
        'baths': 'baths',
        'beds': 'beds',
        'sqft': 'sqft'
    })
    
    # 3. Clean the data (Remove bad rows)
    # Drop rows where sqft or price is missing/zero (vacant land ruins the model)
    df = df.dropna(subset=['price', 'sqft', 'beds', 'baths'])
    df = df[(df['sqft'] > 100) & (df['price'] > 5000)]
    
    # 4. Keep only the columns the ML model cares about
    final_df = df[['address', 'city', 'zip', 'price', 'beds', 'baths', 'sqft', 'stories']]
    
    # 5. Optional: Filter for East Texas (Uncomment the next two lines if you ONLY want East TX)
    # east_tx_cities = ['Tyler', 'Longview', 'Kilgore', 'Athens', 'Mineola', 'Gladewater', 'Henderson', 'Marshall', 'Canton']
    # final_df = final_df[final_df['city'].isin(east_tx_cities)]
    
    # Save the cleaned data
    final_df.to_csv(output_csv, index=False)
    print(f"Success! Cleaned {len(final_df)} properties and saved to {output_csv}.")

if __name__ == "__main__":
    # Using your exact filename
    clean_realtor_kaggle_data('real_estate_texas_500_2024.csv', 'cleaned_texas_training_data.csv')