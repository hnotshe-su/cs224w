import pandas as pd
import geopandas as gpd
import requests
import zipfile
from pathlib import Path

# Use 2024 county data (500k resolution - good balance of detail and file size)
url = 'https://www2.census.gov/geo/tiger/GENZ2024/shp/cb_2024_us_county_500k.zip'
zip_path = (Path(__file__).parent / "../datasets/counties.zip").resolve()
shapefile_name = 'cb_2024_us_county_500k.shp'

# Download with requests (handles SSL better)
if not zip_path.exists():
    print("Downloading Census TIGER county shapefile...")
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    response = requests.get(url, verify=True)
    response.raise_for_status()
    with open(zip_path, 'wb') as f:
        f.write(response.content)
    print("✓ Download complete")
else:
    print(f"✓ Using existing {zip_path}")

# Extract the shapefile to a temp directory in datasets
extract_dir = zip_path.parent
print(f"Extracting shapefile to {extract_dir}...")
with zipfile.ZipFile(zip_path, 'r') as z:
    z.extractall(extract_dir)
print("✓ Extraction complete")

# Load the shapefile (try the expected name, or find any .shp file in the extract directory)
shapefile_path = extract_dir / shapefile_name
if shapefile_path.exists():
    counties_gdf = gpd.read_file(shapefile_path)
else:
    # Fallback: find the .shp file that was extracted
    shp_files = list(extract_dir.glob('*.shp'))
    if shp_files:
        print(f"Using extracted shapefile: {shp_files[0]}")
        counties_gdf = gpd.read_file(shp_files[0])
    else:
        raise FileNotFoundError(f"Could not find {shapefile_name} or any .shp file after extraction in {extract_dir}")

# Extract county info: GEOID, county name, and state FIPS
counties = pd.DataFrame({
    'GEOID': counties_gdf['GEOID'].astype(str),
    'county_name': counties_gdf['NAME'].astype(str),
    'state_fips': counties_gdf['STATEFP'].astype(str),
})

print(f"✓ Loaded {len(counties)} US counties")

# Map FIPS to state abbreviations (includes DC and territories)
fips_to_state = {
    '01': 'AL', '02': 'AK', '04': 'AZ', '05': 'AR', '06': 'CA',
    '08': 'CO', '09': 'CT', '10': 'DE', '11': 'DC', '12': 'FL', '13': 'GA',
    '15': 'HI', '16': 'ID', '17': 'IL', '18': 'IN', '19': 'IA',
    '20': 'KS', '21': 'KY', '22': 'LA', '23': 'ME', '24': 'MD',
    '25': 'MA', '26': 'MI', '27': 'MN', '28': 'MS', '29': 'MO',
    '30': 'MT', '31': 'NE', '32': 'NV', '33': 'NH', '34': 'NJ',
    '35': 'NM', '36': 'NY', '37': 'NC', '38': 'ND', '39': 'OH',
    '40': 'OK', '41': 'OR', '42': 'PA', '44': 'RI', '45': 'SC',
    '46': 'SD', '47': 'TN', '48': 'TX', '49': 'UT', '50': 'VT',
    '51': 'VA', '53': 'WA', '54': 'WV', '55': 'WI', '56': 'WY',
    '60': 'AS',  # American Samoa
    '66': 'GU',  # Guam
    '69': 'MP',  # Northern Mariana Islands
    '72': 'PR',  # Puerto Rico
    '78': 'VI',  # U.S. Virgin Islands
}

counties['state'] = counties['state_fips'].map(fips_to_state)

# Map electricity costs by state (cents per kWh)
electricity_cost_cents_per_kwh = {
    'AL': 15.30, 'AK': 25.36, 'AZ': 14.12, 'AR': 11.99, 'CA': 30.45,
    'CO': 14.87, 'CT': 27.04, 'DE': 14.72, 'DC': 21.98, 'FL': 13.44,
    'GA': 13.46, 'HI': 36.95, 'ID': 10.49, 'IL': 16.02, 'IN': 15.34,
    'IA': 14.45, 'KS': 13.36, 'KY': 12.75, 'LA': 11.67, 'ME': 24.77,
    'MD': 17.49, 'MA': 26.96, 'MI': 17.80, 'MN': 15.05, 'MS': 13.05,
    'MO': 13.91, 'MT': 13.43, 'NE': 11.36, 'NV': 11.22, 'NH': 22.45,
    'NJ': 21.83, 'NM': 14.23, 'NY': 24.54, 'NC': 12.30, 'ND': 10.23,
    'OH': 14.55, 'OK': 12.15, 'OR': 13.52, 'PA': 16.33, 'RI': 24.42,
    'SC': 12.86, 'SD': 12.46, 'TN': 13.06, 'TX': 12.27, 'UT': 12.26,
    'VT': 20.90, 'VA': 12.85, 'WA': 12.75, 'WV': 13.62, 'WI': 16.10,
    'WY': 12.06,
    # Territories (using average or placeholder - update with actual data if available)
    'AS': 20.00,  # American Samoa (placeholder)
    'GU': 20.00,  # Guam (placeholder)
    'MP': 20.00,  # Northern Mariana Islands (placeholder)
    'PR': 20.00,  # Puerto Rico (placeholder)
    'VI': 20.00,  # U.S. Virgin Islands (placeholder)
}

# Add electricity cost to counties dataframe
counties['electricity_cost_cents_per_kwh'] = counties['state'].map(electricity_cost_cents_per_kwh)

# Select only the required columns
counties = counties[['county_name', 'state', 'GEOID', 'electricity_cost_cents_per_kwh']]

print(f"✓ Added state and electricity costs")
print(counties.head())

# Save processed counties data to processed/cleaned_datasets/
out_path = (Path(__file__).parent / "../../processed/cleaned_datasets/counties_eia_clean.csv").resolve()
out_path.parent.mkdir(parents=True, exist_ok=True)
counties.to_csv(out_path, index=False)
print(f"✓ Saved processed counties data to {out_path}")
