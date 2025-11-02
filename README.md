# WiFi Signal Analyzer

This is a complete data science project for an "Introduction to Data Science" course. It demonstrates the full data science lifecycle by collecting, processing, analyzing, and modeling live WiFi network data from an Ubuntu OS, and presenting the findings in an interactive web dashboard.

## Project Features

* **Multi-Location Mapping:** Scans and tags WiFi data with physical locations.
* **Channel Congestion Analysis:** Identifies crowded WiFi channels.
* **Time-Based Performance:** Tracks signal strength fluctuations over time.
* **2.4GHz vs 5GHz Comparison:** Analyzes performance differences between frequency bands.
* **Predictive Modeling:** Predicts signal quality based on network features.
* **Interactive Dashboard:** A web-based UI to filter, visualize, and analyze all data.

## Project Structure

```
WiFi_Signal_Analyzer/
├── venv/                     # Your Python virtual environment
├── models/                   # Stores your .joblib model files
├── visualizations/           # Stores your .png and .html plots
├── wifi_scanner.py           # Phase 1: Data collection
├── data_cleaner.py           # Phase 2: Data cleaning
├── feature_engineering.py    # Phase 2: Feature creation
├── eda.py                    # Phase 3: Static analysis plots
├── models.py                 # Phase 3: Model training
├── visualizations.py         # Phase 4: Interactive HTML plots
├── dashboard.py              # Phase 5: The Dash application
├── requirements.txt          # All Python packages
├── README.md                 # This file
├── wifi_data.csv             # Raw data (output of Phase 1)
├── wifi_data_cleaned.csv     # Cleaned data (output of Phase 2)
└── wifi_data_features.csv    # Final data (output of Phase 2)
```

## How to Run This Project

Follow these steps in order to run the complete pipeline from scratch.

### 1. Initial Setup (Do this once)

1. **Open Terminal:** Open a terminal in the project's root directory.
2. **Install OS Dependencies:** Ensure you have the necessary Ubuntu command-line tools.
   ```
   sudo apt update
   sudo apt install python3-venv python3-pip wireless-tools network-manager iw
   ```
3. **Create Virtual Environment:**
   ```
   python3 -m venv venv
   ```
4. **Activate Environment:**
   ```
   source venv/bin/activate
   ```
5. **Install Python Packages:**
   ```
   pip install -r requirements.txt
   ```

### 2. Run the Full Data Pipeline

Run these commands in order, one after the other.

1. **Activate Environment:** (If not already active)

   ```
   source venv/bin/activate
   ```
2. **Phase 1: Collect Data**

   * This script requires `sudo` to scan networks.
   * Run this in your first location (e.g., "living_room").

   ```
   sudo venv/bin/python wifi_scanner.py
   ```

   * Let it run for 5-10 minutes. Stop with `Ctrl+C`.
   * Move to a new location (e.g., "kitchen") and re-run the command, providing the new location label. Repeat for 2-3 locations.
3. **Phase 2: Process Data**

   * Clean the raw data:

   ```
   python3 data_cleaner.py
   ```

   * Engineer new features (like signal quality, congestion, etc.):

   ```
   python3 feature_engineering.py
   ```
4. **Phase 3: Train Models**

   * This script trains the models and saves them to the `models/` folder.

   ```
   python3 models.py
   ```
5. **Phase 4: Generate Interactive Plots** (Optional)

   * This saves the 4 interactive plots as standalone `.html` files in the `visualizations/` folder.

   ```
   python3 visualizations.py
   ```
6. **Phase 5: Launch the Dashboard**

   * This starts the web server.

   ```
   python3 dashboard.py
   ```

   * Open your web browser and go to the URL shown in the terminal, which is:
     [**http://127.0.0.1:8050/**](http://127.0.0.1:8050/ "null")

## Troubleshooting & Common Issues

* **Error:** `Operation not permitted` or `No scan results`
  * **Cause:** You ran `wifi_scanner.py` without `sudo`.
  * **Fix:** Use the command: `sudo venv/bin/python wifi_scanner.py`
* **Error:** `Permission denied` when trying to delete `wifi_data.csv` (or you see a  **lock icon** ).
  * **Cause:** The file was created by `root` (via `sudo`) and your user doesn't own it.
  * **Fix 1 (Delete):** `sudo rm wifi_data.csv`
  * **Fix 2 (Take Ownership):** `sudo chown $(whoami):$(whoami) wifi_data.csv`
* **Error:** `ModuleNotFoundError: No module named 'pandas'` (or `dash`, `plotly`, etc.)
  * **Cause:** Your virtual environment (`venv`) is not activated.
  * **Fix:** Run `source venv/bin/activate` before running any `python3` command.
* **Error:** `dash.exceptions.ObsoleteAttributeException: app.run_server has been replaced by app.run`
  * **Cause:** You are using an old version of `dashboard.py`.
  * **Fix:** Ensure the last line of `dashboard.py` is `app.run(debug=True)`.
* **Problem:** The "Location Heatmap" in the dashboard is just a single row.
  * **Cause:** This is not an error. It means you only collected data for one `location_label`.
  * **Fix:** Run `wifi_scanner.py` in a *second* location (e.g., "kitchen"), then re-run the full pipeline (cleaner, features, dashboard). The heatmap will then show both rows for comparison.
