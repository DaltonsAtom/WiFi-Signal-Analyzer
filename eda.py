# eda.py

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import logging
import os

# --- Configuration ---
FEATURES_DATA_FILE = 'wifi_data_features.csv'
VISUALIZATIONS_DIR = 'visualizations'

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)


def perform_eda(input_file):
    """
    Loads the feature-rich data and performs Exploratory Data Analysis.
    - Prints statistical summaries.
    - Generates and saves visualizations.
    """

    # --- 1. Load Data ---
    logging.info(f"Loading data from {input_file} for EDA...")
    if not os.path.exists(input_file):
        logging.error(f"Input file not found: {input_file}. Please run feature_engineering.py first.")
        return

    try:
        df = pd.read_csv(input_file, parse_dates=['timestamp'])
        logging.info(f"Loaded {df.shape[0]} rows.")
    except Exception as e:
        logging.error(f"Error loading CSV: {e}")
        return

    if df.empty:
        logging.warning("Data file is empty. Skipping EDA.")
        return

    # Create visualizations directory if it doesn't exist
    os.makedirs(VISUALIZATIONS_DIR, exist_ok=True)
    logging.info(f"Visualizations will be saved to '{VISUALIZATIONS_DIR}/'")

    # --- 2. Statistical Summary ---
    logging.info("--- Descriptive Statistics ---")
    # .describe() works on numeric columns
    print(df.describe())
    print("\n")

    logging.info("--- Categorical Data Summary ---")
    print("Location Labels:")
    print(df['location_label'].value_counts())
    print("\nSignal Quality:")
    # Define order for signal quality
    quality_order = ['Poor', 'Weak', 'Fair', 'Good', 'Excellent']
    print(df['signal_quality'].value_counts().reindex(quality_order))
    print("\nFrequency Bands:")
    print(df['frequency_band'].value_counts())

    # --- 3. Visualization 1: Signal Strength Distribution (Histogram) ---
    logging.info("Generating: 1. Signal Strength Distribution")
    plt.figure(figsize=(10, 6))
    sns.histplot(df['signal_strength_dbm'], kde=True, bins=30)
    plt.title('Distribution of WiFi Signal Strength (dBm)')
    plt.xlabel('Signal Strength (dBm)')
    plt.ylabel('Frequency')
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.savefig(os.path.join(VISUALIZATIONS_DIR, '1_signal_strength_distribution.png'))
    plt.close()

    # --- 4. Visualization 2: Signal Quality Distribution (Bar Chart) ---
    logging.info("Generating: 2. Signal Quality Distribution")
    plt.figure(figsize=(10, 6))
    # Updated call to address FutureWarning
    sns.countplot(
        data=df,
        x='signal_quality',
        order=quality_order,
        hue='signal_quality',  # Use hue for color mapping
        palette='viridis',  # Keep palette
        legend=False  # Disable the legend as it's redundant
    )
    plt.title('Distribution of Signal Quality')
    plt.xlabel('Signal Quality')
    plt.ylabel('Count')
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.savefig(os.path.join(VISUALIZATIONS_DIR, '2_signal_quality_distribution.png'))
    plt.close()

    # --- 5. Visualization 3: Signal Strength by Location (Box Plot) ---
    logging.info("Generating: 3. Signal Strength by Location")
    plt.figure(figsize=(12, 7))
    sns.boxplot(data=df, x='location_label', y='signal_strength_dbm')
    plt.title('Signal Strength (dBm) by Location')
    plt.xlabel('Location')
    plt.ylabel('Signal Strength (dBm)')
    plt.xticks(rotation=45)
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.savefig(os.path.join(VISUALIZATIONS_DIR, '3_signal_by_location.png'))
    plt.close()

    # --- 6. Visualization 4: Congestion vs. Signal (Scatter Plot) ---
    logging.info("Generating: 4. Congestion vs. Signal Strength")
    plt.figure(figsize=(10, 6))
    sns.scatterplot(
        data=df,
        x='channel_congestion',
        y='signal_strength_dbm',
        hue='frequency_band',
        alpha=0.6
    )
    plt.title('Signal Strength vs. Channel Congestion')
    plt.xlabel('Channel Congestion (Networks on same channel)')
    plt.ylabel('Signal Strength (dBm)')
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.savefig(os.path.join(VISUALIZATIONS_DIR, '4_congestion_vs_signal.png'))
    plt.close()

    logging.info("EDA complete. All plots saved.")


if __name__ == "__main__":
    logging.info("--- Phase 3: Exploratory Data Analysis Started ---")
    perform_eda(FEATURES_DATA_FILE)
    logging.info("--- Phase 3: Exploratory Data Analysis Finished ---")

