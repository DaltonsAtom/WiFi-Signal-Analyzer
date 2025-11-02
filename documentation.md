# WiFi Signal Analyzer: A Data Science Project Report

**Course:** Introduction to Data Science

**Author:** Priyank Jain

**Date:** November 2, 2025

## 1. Problem Definition and Objectives

### 1.1. Problem Definition

In any wireless environment (home, office, or campus), the performance, speed, and reliability of a WiFi connection are critical. Users often experience "bad WiFi" without understanding the root cause. This poor performance can be due to low signal strength, interference from other networks, poor channel selection, or network instability.

This project implements a data-driven approach to analyze a local WiFi environment. It follows the complete data science lifecycle to move from raw network data to actionable insights and recommendations.

### 1.2. Objectives

The primary goal is to build a "WiFi Signal Analyzer" tool that can:

1. **Collect and Map Data:** Systematically scan the WiFi environment at different physical locations and store time-series data.
2. **Analyze Channel Congestion:** Identify which WiFi channels (on both 2.4GHz and 5GHz bands) are the most crowded.
3. **Track Performance Over Time:** Observe and quantify the stability of different WiFi networks.
4. **Compare Network Performance:** Use multiple metrics to compare networks and identify the "best" one.
5. **Build Predictive Models:** Use machine learning to predict network performance based on its characteristics.
6. **Visualize Findings:** Present all insights in an interactive, user-friendly dashboard for easy analysis.

## 2. Data Collection Methodology

Data was collected using a custom Python script (`wifi_scanner.py`) designed to run on an Ubuntu OS.

* **Tools Used:** The script utilizes the `subprocess` module in Python to call native Ubuntu command-line tools.
  * `iw dev`: Used to automatically detect the name of the wireless interface (e.g., `wlo1`).
  * `iwlist [interface] scan`: This is the primary scanning tool. It was chosen because it provides the most detailed information, including  **Signal Level in dBm** , which is the core metric for our analysis. This command requires `sudo` privileges.
* **Process:**
  1. The user is prompted to enter a `location_label` (e.g., `living_room`, `floor_3`). This manually tags all subsequent data with a physical location.
  2. The user is prompted for a `scan_interval` in seconds.
  3. The script enters a continuous loop, performing a full `iwlist` scan at the specified interval.
  4. The raw text output from the scan is parsed using Regular Expressions (regex) to extract key-value pairs for each detected network.
* **Data Structure:** Each scan captures all visible networks, and each network is saved as a new row in `wifi_data.csv` with the following columns:
  * `timestamp`
  * `ssid` (Network Name)
  * `bssid` (Access Point MAC Address)
  * `signal_strength_dbm`
  * `channel`
  * `frequency_band` (Derived from channel)
  * `security_type`
  * `location_label` (From user input)

## 3. Data Cleaning Steps

Raw data from `wifi_data.csv` was processed by `data_cleaner.py` to prepare it for analysis.

1. **Loading Data:** The raw CSV was loaded into a `pandas` DataFrame.
2. **Type Conversion:**
   * `timestamp` was converted from an object (string) to a `datetime` object for time-series analysis.
   * `signal_strength_dbm` and `channel` were converted to numeric types, as the raw scan can sometimes include non-numeric text.
3. **Handling Missing Data:** Some networks broadcast without a name (a "hidden SSID"). These were filled with the string `"<hidden_ssid>"` during parsing, so no rows were dropped for this.
4. **Duplicate Removal:** The script identified and dropped `complete duplicates` (rows where all values were identical), which can occur if scans run too quickly.
5. **Data Validation:** An explicit check was performed to ensure `signal_strength_dbm` values were within a realistic range (e.g., -100 to -10 dBm). No outliers were detected in the sample dataset.
6. **Output:** The cleaned and validated DataFrame was saved to a new file, `wifi_data_cleaned.csv`.

## 4. EDA Insights Discovered

Exploratory Data Analysis was performed by `eda.py` on the cleaned, feature-engineered data (`wifi_data_features.csv`).

* **Statistical Summary:**
  * The average signal strength (`signal_strength_dbm`) was -73.04 dBm, with a wide range from -94 dBm (very weak) to -39 dBm (very strong).
  * The `channel_congestion` metric was 1.0 for all scans, indicating that at the sampled intervals, no two networks were detected on the same channel  *at the same time* . This suggests the scan interval may be too long to capture micro-congestion.
* **Key Visual Insights:**
  1. **Signal Strength Distribution:** The histogram of signal strength was bimodal, showing two distinct peaks. This is typical and represents the two main groups of networks: weaker, long-range 2.4GHz signals and stronger, short-range 5GHz signals.
  2. **Signal Quality Distribution:** The categorical `signal_quality` feature showed that the majority of detected signals were "Poor" (125) or "Weak" (118), which is expected as the scan picks up many distant, irrelevant networks.
  3. **Band Comparison:** The data was composed of 265 (62%) 2.4GHz networks and 161 (38%) 5GHz networks.
  4. **Channel Crowding:** The bar charts clearly showed that **Channel 6** on the 2.4GHz band and **Channel 36** on the 5GHz band were the most heavily used, indicating potential sources of interference.

## 5. Feature Engineering Rationale

To make the data more useful for modeling and visualization, three new features were engineered in `feature_engineering.py`:

1. **`signal_quality` (Categorical):**
   * **Rationale:** Signal strength in dBm is a scientific measure. For a user-facing dashboard, it's more intuitive to have simple categories.
   * **Logic:** A `pandas.cut` function was used to map `signal_strength_dbm` to categories: "Excellent" (>-50), "Good" (-50 to -67), "Fair" (-67 to -70), "Weak" (-70 to -80), and "Poor" (<-80).
2. **`channel_congestion` (Numeric):**
   * **Rationale:** To quantify how "crowded" a channel is. A network on a clear channel should perform better than a network on a channel with 10 other networks.
   * **Logic:** For each row (network), the script counts how many *other* networks were seen *at the exact same timestamp* and on the  *exact same channel* .
3. **`signal_stability_std` (Numeric):**
   * **Rationale:** A strong signal is not useful if it's unstable. This feature measures reliability.
   * **Logic:** The script groups the data by `ssid`, `bssid`, and `location_label` and calculates the **standard deviation** of `signal_strength_dbm` for each group. A low value (near 0.0) means a very stable signal, while a high value means a fluctuating, unreliable signal.

## 6. Model Selection and Justification

Two simple machine learning models were built to demonstrate the "Modeling" phase of the data science lifecycle.

### 6.1. Model 1: Linear Regression (Signal Strength Predictor)

* **Objective:** To predict the continuous `signal_strength_dbm` value.
* **Features:** `['location_label', 'channel', 'frequency_band']` (all categorical, so they were one-hot encoded).
* **Justification:** Linear Regression was chosen for its simplicity and interpretability. The goal was to test the hypothesis: "Can I predict how *strong* a signal will be just by knowing *where* I am and what *channel* it's on?"

### 6.2. Model 2: Decision Tree (Signal Quality Classifier)

* **Objective:** To predict the categorical `signal_quality` (e.g., "Poor", "Good").
* **Features:** `['signal_strength_dbm', 'channel_congestion', 'signal_stability_std']`
* **Justification:** A Decision Tree was chosen because it's excellent at learning simple, non-linear rules from data. It's also highly interpretable, as we can visualize the "rules" it learns (e.g., "IF signal_strength_dbm < -80 THEN quality = 'Poor'").

## 7. Model Performance Metrics

### 7.1. Linear Regression

* **R-squared (R2): 0.06**
* **Mean Absolute Error (MAE): 13.81 dBm**
* **Interpretation:** This is a very poor-performing model, and that itself is a key finding. An R2 of 0.06 means our features (location, channel) can **only explain 6%** of the variance in signal strength. This proves that other, unmeasured factors—primarily **physical distance to the router** and  **obstructions (walls)** —are the dominant variables, not the channel or frequency.

### 7.2. Decision Tree Classifier

* **Accuracy: 100.00%**
* **Classification Report:** Precision, Recall, and F1-score were all 1.0 for every class.
* **Interpretation:** The model achieved perfect accuracy. This is a classic, textbook example of  **Target Leakage** .
  * **Cause:** The target variable, `signal_quality`, was *engineered directly* from the `signal_strength_dbm` feature.
  * **Result:** We asked the model to predict `signal_quality` using `signal_strength_dbm`. The model simply learned the exact rules we defined in the feature engineering step (e.g., `IF signal_strength_dbm <= -80, predict 'Poor'`).
  * **Conclusion:** This model is not useful for real-world prediction, but it serves as a critical lesson in the data science lifecycle: **model evaluation must always be considered in the context of feature engineering.**

## 8. Visualizations Interpretation

The `dashboard.py` file combines all data into four interactive `plotly` visualizations:

1. **Signal Strength Over Time:** This line graph tracks the signal strength of the top 10 most-seen networks. It is crucial for visualizing  **signal stability** . For mesh networks (like `IIITDM` in the sample data), it correctly shows multiple lines for the same SSID, one for each unique BSSID (access point), allowing for analysis of roaming performance.
2. **Channel Distribution:** This bar chart is the core of our congestion analysis. It clearly visualizes which channels on both the 2.4GHz and 5GHz bands are the most crowded. In our data, **Channel 6 (2.4GHz)** and **Channel 36 (5GHz)** were the most congested.
3. **Location Heatmap:** This heatmap plots `location_label` on the y-axis and `ssid` on the x-axis, with the color representing the average signal strength. It is designed to answer, "Which network is strongest in which room?" *Note: This chart requires data from at least two locations to be effective.*
4. **Network Comparison Radar Chart:** This chart provides a simple, multi-dimensional comparison of the top 5 networks. It plots **Average Signal** (higher is better), **Signal Stability** (higher is better; inverted from standard deviation), and **Low Congestion** (higher is better; inverted from congestion score). It allows for a quick, holistic "best network" recommendation.

## 9. Key Findings and Recommendations

1. **Finding:** The most congested channels in the scanned area are **Channel 6 (2.4GHz)** and  **Channel 36 (5GHz)** .
   * **Recommendation:** For 2.4GHz routers, manually set the channel to 1 or 11, as these appear less crowded. For 5GHz, any channel *other* than 36 would likely offer less interference.
2. **Finding:** The `IIITDM` network is a mesh network with multiple access points (BSSIDs). Its signal strength is high but can fluctuate as a device roams between access points.
   * **Recommendation:** This network is performing as designed. The slight fluctuations are normal and preferable to a single, distant access point.
3. **Finding:** The `SMILE` network, while weaker than `IIITDM`, showed very high stability (low standard deviation).
   * **Recommendation:** This network would be an excellent, reliable choice for tasks that require a consistent connection but not high speed, such as IoT devices, smart speakers, or background tasks.
4. **Finding:** The Linear Regression model proved that `location` and `channel` are very poor predictors of signal strength.
   * **Recommendation:** This confirms that to improve signal strength, the user's focus should be on physical proximity to the router, not just changing channels.

## 10. Limitations and Future Improvements

* **Limitation:** The `channel_congestion` metric is basic. It only counts networks at a single snapshot in time.
  * **Future Improvement:** A more advanced metric would involve analyzing **packet loss** or **latency** by actively running `ping` commands to each access point.
* **Limitation:** The data collection interval (e.g., 10-60 seconds) is too slow to capture real-time fluctuations or short-term congestion.
  * **Future Improvement:** Use a more advanced tool (like `tshark` or `airodump-ng`) for passive, high-speed packet capture.
* **Limitation:** Location tagging is manual.
  * **Future Improvement:** With enough data, one could build an "indoor GPS" model. This ML model would *predict* the `location_label` based on the unique "fingerprint" of signal strengths from all visible access points.
* **Limitation:** The classification model exhibits target leakage.
  * **Future Improvement:** A more useful model would predict `signal_quality` *without* using `signal_strength_dbm`. It would instead try to predict quality using only `channel`, `frequency_band`, `channel_congestion`, and `security_type`, which would be a much more challenging and realistic modeling problem.
