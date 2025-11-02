# data_cleaner.py

import pandas as pd
import logging
import os

# --- Configuration ---
RAW_DATA_FILE = 'wifi_data.csv'
CLEANED_DATA_FILE = 'wifi_data_cleaned.csv'

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)


def clean_data(input_file, output_file):
    """
    Loads the raw WiFi data, cleans it, and saves it to a new CSV file.

    Cleaning steps:
    1.  Load data
    2.  Handle missing values (drop rows with critical missing data)
    3.  Convert data types (timestamp, signal_strength_dbm, channel)
    4.  Drop duplicate scan entries (same timestamp + bssid)
    5.  Validate data ranges (signal strength, channel)
    """

    # --- 1. Load Data ---
    logging.info(f"Loading raw data from {input_file}...")
    if not os.path.exists(input_file):
        logging.error(f"Input file not found: {input_file}. Please run wifi_scanner.py first.")
        return

    try:
        df = pd.read_csv(input_file)
        logging.info(f"Loaded {df.shape[0]} rows and {df.shape[1]} columns.")
    except pd.errors.EmptyDataError:
        logging.error(f"Raw data file is empty: {input_file}")
        return
    except Exception as e:
        logging.error(f"Error loading CSV: {e}")
        return

    # --- 2. Handle Missing Values ---
    initial_rows = df.shape[0]
    # Drop rows where essential data is missing
    critical_columns = ['timestamp', 'bssid', 'signal_strength_dbm', 'channel', 'location_label']
    df.dropna(subset=critical_columns, inplace=True)
    rows_dropped = initial_rows - df.shape[0]
    if rows_dropped > 0:
        logging.info(f"Dropped {rows_dropped} rows due to missing critical data.")

    # --- 3. Convert Data Types ---
    logging.info("Converting data types...")
    try:
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        df['signal_strength_dbm'] = pd.to_numeric(df['signal_strength_dbm'], errors='coerce')
        df['channel'] = pd.to_numeric(df['channel'], errors='coerce')
    except Exception as e:
        logging.error(f"Error during data type conversion: {e}")
        return

    # Handle any conversion errors that created NaNs
    df.dropna(subset=['signal_strength_dbm', 'channel'], inplace=True)

    # --- 4. Drop Duplicate Scan Entries ---
    initial_rows = df.shape[0]
    # A "duplicate" is the same BSSID scanned at the exact same timestamp
    df.drop_duplicates(subset=['timestamp', 'bssid'], inplace=True)
    rows_dropped = initial_rows - df.shape[0]
    if rows_dropped > 0:
        logging.info(f"Dropped {rows_dropped} duplicate scan entries.")

    # --- 5. Validate Data Ranges ---
    initial_rows = df.shape[0]
    # Apply known valid ranges for WiFi data
    df = df[df['signal_strength_dbm'].between(-100, -10)]
    df = df[df['channel'].between(1, 196)]  # Covers 2.4GHz, 5GHz, and potential 6GHz

    rows_dropped = initial_rows - df.shape[0]
    if rows_dropped > 0:
        logging.info(f"Dropped {rows_dropped} rows due to invalid data ranges (signal or channel).")

    # --- 6. Final Check and Save ---
    if df.empty:
        logging.warning("No data left after cleaning. Exiting.")
        return

    logging.info(f"Cleaning complete. Final dataset has {df.shape[0]} rows.")

    try:
        df.to_csv(output_file, index=False)
        logging.info(f"Cleaned data saved to {output_file}")
    except IOError as e:
        logging.error(f"Could not write to output file {output_file}: {e}")


if __name__ == "__main__":
    logging.info("--- Phase 2: Data Cleaning Started ---")
    clean_data(RAW_DATA_FILE, CLEANED_DATA_FILE)
    logging.info("--- Phase 2: Data Cleaning Finished ---")
