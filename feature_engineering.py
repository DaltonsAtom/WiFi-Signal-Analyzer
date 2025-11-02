# feature_engineering.py

import pandas as pd
import numpy as np
import logging
import os

# --- Configuration ---
CLEANED_DATA_FILE = 'wifi_data_cleaned.csv'
FEATURES_DATA_FILE = 'wifi_data_features.csv'

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)


def engineer_features(input_file, output_file):
    """
    Loads the cleaned WiFi data and engineers new features for analysis.

    New Features:
    1.  signal_quality: Categorical rating of signal strength.
    2.  channel_congestion: Count of networks on the same channel, at the same time, at the same location.
    3.  signal_stability: Standard deviation of a network's signal at a specific location over time.
    """

    # --- 1. Load Cleaned Data ---
    logging.info(f"Loading cleaned data from {input_file}...")
    if not os.path.exists(input_file):
        logging.error(f"Input file not found: {input_file}. Please run data_cleaner.py first.")
        return

    try:
        df = pd.read_csv(input_file, parse_dates=['timestamp'])
        logging.info(f"Loaded {df.shape[0]} rows.")
    except Exception as e:
        logging.error(f"Error loading CSV: {e}")
        return

    if df.empty:
        logging.warning("Cleaned data file is empty. No features to engineer.")
        return

    # --- 2. Feature 1: Signal Quality ---
    logging.info("Engineering 'signal_quality' feature...")
    # Define the bins and labels for signal strength (dBm)
    # > -50 dBm: Excellent
    # -51 to -67 dBm: Good
    # -68 to -75 dBm: Fair
    # -76 to -85 dBm: Weak
    # < -85 dBm: Poor
    bins = [-101, -86, -76, -68, -51, -10]
    labels = ['Poor', 'Weak', 'Fair', 'Good', 'Excellent']

    df['signal_quality'] = pd.cut(df['signal_strength_dbm'], bins=bins, labels=labels, right=True)

    # --- 3. Feature 2: Channel Congestion ---
    logging.info("Engineering 'channel_congestion' feature...")
    # This is a key metric.
    # We group by the scan (timestamp + location) AND the channel.
    # Then we count how many BSSIDs are in that group.
    # 'transform' maps this count back to every row in the original dataframe.
    congestion_score = df.groupby(
        ['timestamp', 'location_label', 'channel']
    )['bssid'].transform('count')

    df['channel_congestion'] = congestion_score

    # --- 4. Feature 3: Signal Stability ---
    logging.info("Engineering 'signal_stability_std' feature...")
    # This measures signal fluctuation for one BSSID at one location.
    # We group by BSSID and Location, then find the standard deviation of its signal.
    # 'transform' maps this std value back to all rows for that BSSID/Location.
    stability_score = df.groupby(
        ['bssid', 'location_label']
    )['signal_strength_dbm'].transform('std')

    # fillna(0) is crucial: if a network was only seen once, its std dev is NaN.
    # We set it to 0, meaning "perfectly stable" (as it hasn't fluctuated).
    df['signal_stability_std'] = stability_score.fillna(0)

    # --- 5. Final Check and Save ---
    logging.info("Feature engineering complete.")
    logging.info("Sample of new features:")
    print(df[['ssid', 'location_label', 'signal_strength_dbm', 'signal_quality', 'channel_congestion',
              'signal_stability_std']].head())

    try:
        df.to_csv(output_file, index=False)
        logging.info(f"Feature-rich data saved to {output_file}")
    except IOError as e:
        logging.error(f"Could not write to output file {output_file}: {e}")


if __name__ == "__main__":
    logging.info("--- Phase 2: Feature Engineering Started ---")
    engineer_features(CLEANED_DATA_FILE, FEATURES_DATA_FILE)
    logging.info("--- Phase 2: Feature Engineering Finished ---")
