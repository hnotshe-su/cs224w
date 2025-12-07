#!/usr/bin/env python3
"""
Analyze download speeds across all US counties using Ookla performance data.

This script:
- Loads Ookla performance tiles from local parquet file
- Geocodes tiles to all US counties using spatial joins
- Calculates weighted averages for each county
- Outputs a CSV with county-level metrics

Requires:
- data/raw/datasets/2024-10-01_performance_{fixed}_tiles.parquet
- data/raw/datasets/counties.zip
"""

from datetime import datetime
from pathlib import Path
import argparse
import requests

import geopandas as gp
import pandas as pd
import numpy as np


def quarter_start(year: int, q: int) -> datetime:
    """Get the start date of a quarter."""
    if not 1 <= q <= 4:
        raise ValueError("Quarter must be within [1, 2, 3, 4]")
    month = [1, 4, 7, 10]
    return datetime(year, month[q - 1], 1)


def get_tile_url(service_type: str, year: int, q: int) -> str:
    """Generate Ookla tile URL for a given service type, year, and quarter."""
    dt = quarter_start(year, q)
    base_url = "https://ookla-open-data.s3-us-west-2.amazonaws.com/shapefiles/performance"
    url = f"{base_url}/type%3D{service_type}/year%3D{dt:%Y}/quarter%3D{q}/{dt:%Y-%m-%d}_performance_{service_type}_tiles.zip"
    return url


def load_tiles(data_dir: Path, year: int = 2024, quarter: int = 4):
    """Load Ookla performance tiles - try local files first, then download if needed."""
    dt = quarter_start(year, quarter)
    filename = f'{dt:%Y-%m-%d}_performance_fixed_tiles'
    
    # First try local parquet file
    parquet_file = data_dir / f'{filename}.parquet'
    if parquet_file.exists():
        print(f"Attempting to load from local parquet file: {parquet_file}")
        try:
            tiles = gp.read_parquet(parquet_file)
            print(f"Loaded {len(tiles)} tiles from parquet file")
            return tiles
        except (ValueError, ImportError):
            print("Parquet file missing geo metadata, will try zip file instead...")
    
    # Try local zip file
    zip_file = data_dir / f'{filename}.zip'
    if zip_file.exists():
        print(f"Loading from local zip file: {zip_file}")
        tiles = gp.read_file(f"zip://{zip_file}")
        print(f"Loaded {len(tiles)} tiles from local zip file")
        return tiles
    
    # Download from URL like the original notebook
    print(f"Downloading tiles from Ookla (year={year}, quarter={quarter})...")
    tile_url = get_tile_url("fixed", year, quarter)
    print(f"URL: {tile_url}")
    
    # Download and save the zip file first
    print(f"Downloading and saving dataset to: {zip_file}")
    try:
        response = requests.get(tile_url, verify=True, timeout=300)
        response.raise_for_status()
        with open(zip_file, 'wb') as f:
            f.write(response.content)
        print(f"✓ Saved dataset to {zip_file}")
    except requests.exceptions.SSLError:
        # Fallback: try without SSL verification (some systems have cert issues)
        print("SSL verification failed, retrying without verification...")
        response = requests.get(tile_url, verify=False, timeout=300)
        response.raise_for_status()
        with open(zip_file, 'wb') as f:
            f.write(response.content)
        print(f"✓ Saved dataset to {zip_file}")
    
    # Load from the saved zip file
    tiles = gp.read_file(f"zip://{zip_file}")
    print(f"Loaded {len(tiles)} tiles from zip file")
    
    return tiles


def load_counties(data_dir: Path):
    """Load all US county boundaries from local file."""
    local_county_file = data_dir / 'counties.zip'
    
    if not local_county_file.exists():
        raise FileNotFoundError(
            f"County file not found: {local_county_file}\n"
            f"Please ensure the file exists in {data_dir}"
        )
    
    print(f"Loading counties from local file: {local_county_file}")
    counties = gp.read_file(f"zip://{local_county_file}")
    
    # Ensure CRS is 4326 (WGS84) to match tiles
    counties = counties.to_crs(4326)
    print(f"Loaded {len(counties)} counties")
    return counties


def join_tiles_to_counties(tiles, counties):
    """Join tiles to counties using spatial join."""
    print("Joining tiles to counties (this may take a while)...")
    # Use predicate='intersects' (new API) - equivalent to op='intersects' in old API
    tiles_in_counties = gp.sjoin(tiles, counties, how="inner", predicate='intersects')
    
    # Convert to Mbps for easier reading (matching original notebook)
    tiles_in_counties['avg_d_mbps'] = tiles_in_counties['avg_d_kbps'] / 1000
    tiles_in_counties['avg_u_mbps'] = tiles_in_counties['avg_u_kbps'] / 1000
    
    print(f"Found {len(tiles_in_counties)} tiles intersecting with counties")
    return tiles_in_counties


def calculate_county_stats(tiles_in_counties):
    """Calculate weighted average metrics for each county (matching original notebook pattern)."""
    print("Calculating county statistics...")
    
    # Group by GEOID and NAMELSAD (matching original notebook)
    # Calculate weighted averages using tests as weights
    county_stats = (
        tiles_in_counties.groupby(["GEOID", "NAMELSAD"])
        .apply(
            lambda x: pd.Series(
                {
                    "Avg_download_mbps": np.average(x["avg_d_mbps"], weights=x["tests"]),
                    "Avg_upload_mbps": np.average(x["avg_u_mbps"], weights=x["tests"]),
                    "Avg_latency_ms": np.average(x["avg_lat_ms"], weights=x["tests"]),
                }
            )
        )
        .reset_index()
    )
    
    # Keep only GEOID and the three metrics for final output
    county_output = county_stats[["GEOID", "Avg_download_mbps", "Avg_upload_mbps", "Avg_latency_ms"]].copy()
    
    print(f"Calculated statistics for {len(county_output)} counties")
    return county_output


def main():
    parser = argparse.ArgumentParser(
        description="Analyze download speeds across all US counties using fixed broadband data"
    )
    
    # Setup paths - use absolute paths from script location (works regardless of cwd)
    script_dir = Path(__file__).resolve().parent
    # Script is in data/raw/clean_scripts/, so go up one level to data/raw/, then into datasets
    data_dir = script_dir.parent / "datasets"
    # Output to data/processed/cleaned_datasets/ to match other clean scripts
    output_dir = script_dir.parent.parent / "processed" / "cleaned_datasets"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Load data (always fixed broadband, 2024 Q4)
    tiles = load_tiles(data_dir, year=2024, quarter=4)
    counties = load_counties(data_dir)
    
    # Join tiles to counties
    tiles_in_counties = join_tiles_to_counties(tiles, counties)
    
    # Calculate statistics and get output (includes all counties)
    county_output = calculate_county_stats(tiles_in_counties)
    
    # Fixed output filename
    output_csv = output_dir / "ookla_clean.csv"
    
    # Save CSV
    county_output.to_csv(output_csv, index=False)
    print(f"\n✓ Saved county-level statistics to {output_csv}")
    print(f"   Columns: GEOID, Avg_download_mbps, Avg_upload_mbps, Avg_latency_ms")
    print(f"   Total counties: {len(county_output)}")


if __name__ == "__main__":
    main()
