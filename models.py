# models.py

import pandas as pd
import logging
import os
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, LabelEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

# Models
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeClassifier

# Metrics
from sklearn.metrics import mean_absolute_error, r2_score, accuracy_score, classification_report

# --- Configuration ---
FEATURES_DATA_FILE = 'wifi_data_features.csv'
MODELS_DIR = 'models'

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)


def build_models(input_file):
    """
    Loads data, prepares features, builds, trains, evaluates,
    and saves machine learning models.
    """

    # --- 1. Load Data ---
    logging.info(f"Loading data from {input_file} for modeling...")
    if not os.path.exists(input_file):
        logging.error(f"Input file not found: {input_file}. Please run feature_engineering.py first.")
        return

    try:
        df = pd.read_csv(input_file, parse_dates=['timestamp'])
        logging.info(f"Loaded {df.shape[0]} rows.")
    except Exception as e:
        logging.error(f"Error loading CSV: {e}")
        return

    # --- Data Quality Check ---
    if df.shape[0] < 50:
        logging.warning(f"Warning: Dataset is very small ({df.shape[0]} rows).")
        logging.warning("Models may be inaccurate or fail. Recommend collecting more data.")
        if df.shape[0] < 2:
            logging.error("Not enough data to train. Exiting.")
            return

    # Create models directory
    os.makedirs(MODELS_DIR, exist_ok=True)
    logging.info(f"Models will be saved to '{MODELS_DIR}/'")

    # --- 2. Model 1: Signal Strength Prediction (Regression) ---
    logging.info("--- Building Model 1: Signal Strength Predictor (Linear Regression) ---")

    # Define features (X) and target (y)
    # We predict signal strength based on location, channel, and band
    features_reg = ['location_label', 'channel', 'frequency_band']
    target_reg = 'signal_strength_dbm'

    # Drop rows where any of these are missing
    df_reg = df.dropna(subset=features_reg + [target_reg])

    if df_reg.empty:
        logging.error("No data available for regression model after dropping NaNs.")
    else:
        X_reg = df_reg[features_reg]
        y_reg = df_reg[target_reg]

        # Preprocessing: One-hot encode categorical features
        categorical_features_reg = ['location_label', 'frequency_band']
        numeric_features_reg = ['channel']

        preprocessor_reg = ColumnTransformer(
            transformers=[
                ('num', 'passthrough', numeric_features_reg),
                ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features_reg)
            ])

        # Create the full pipeline
        pipeline_reg = Pipeline(steps=[
            ('preprocessor', preprocessor_reg),
            ('model', LinearRegression())
        ])

        # Split data
        X_train_reg, X_test_reg, y_train_reg, y_test_reg = train_test_split(
            X_reg, y_reg, test_size=0.2, random_state=42
        )

        # Train model
        pipeline_reg.fit(X_train_reg, y_train_reg)
        logging.info("Regression model trained.")

        # Evaluate model
        y_pred_reg = pipeline_reg.predict(X_test_reg)
        mae = mean_absolute_error(y_test_reg, y_pred_reg)
        r2 = r2_score(y_test_reg, y_pred_reg)

        logging.info("--- Regression Model Evaluation ---")
        print(f"  Target: {target_reg}")
        print(f"  Features: {features_reg}")
        print(f"  Mean Absolute Error (MAE): {mae:.2f} dBm")
        print(f"  R-squared (R2): {r2:.2f}")

        # Save model
        model_reg_path = os.path.join(MODELS_DIR, 'signal_predictor.joblib')
        joblib.dump(pipeline_reg, model_reg_path)
        logging.info(f"Regression model saved to {model_reg_path}")

    # --- 3. Model 2: Signal Quality Classification (Decision Tree) ---
    logging.info("\n--- Building Model 2: Signal Quality Classifier (Decision Tree) ---")

    # Define features (X) and target (y)
    # We predict quality based on signal, congestion, and stability
    features_cls = ['signal_strength_dbm', 'channel_congestion', 'signal_stability_std']
    target_cls = 'signal_quality'

    # Drop rows where these are missing
    df_cls = df.dropna(subset=features_cls + [target_cls])

    if df_cls.empty:
        logging.error("No data available for classification model after dropping NaNs.")
    else:
        X_cls = df_cls[features_cls]
        y_cls_raw = df_cls[target_cls]

        # We must LabelEncode the target variable (e.g., 'Good' -> 2)
        le = LabelEncoder()
        y_cls = le.fit_transform(y_cls_raw)

        # Create a pipeline (simple, as features are already numeric)
        # We add an imputer just in case, though we dropped NaNs
        pipeline_cls = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='median')),
            ('model', DecisionTreeClassifier(random_state=42))
        ])

        # Split data
        X_train_cls, X_test_cls, y_train_cls, y_test_cls = train_test_split(
            X_cls, y_cls, test_size=0.2, random_state=42, stratify=y_cls if len(set(y_cls)) > 1 else None
        )

        # Train model
        pipeline_cls.fit(X_train_cls, y_train_cls)
        logging.info("Classification model trained.")

        # Evaluate model
        y_pred_cls = pipeline_cls.predict(X_test_cls)
        accuracy = accuracy_score(y_test_cls, y_pred_cls)

        logging.info("--- Classification Model Evaluation ---")
        print(f"  Target: {target_cls}")
        print(f"  Features: {features_cls}")
        print(f"  Accuracy: {accuracy * 100:.2f}%")

        # Show full classification report
        try:
            print(classification_report(
                y_test_cls,
                y_pred_cls,
                target_names=le.classes_,
                zero_division=0
            ))
        except Exception as e:
            logging.warning(f"Could not generate classification report: {e}")

        # Save model and the label encoder
        model_cls_path = os.path.join(MODELS_DIR, 'quality_classifier.joblib')
        encoder_path = os.path.join(MODELS_DIR, 'quality_label_encoder.joblib')

        joblib.dump(pipeline_cls, model_cls_path)
        joblib.dump(le, encoder_path)
        logging.info(f"Classification model saved to {model_cls_path}")
        logging.info(f"Label encoder saved to {encoder_path}")

    logging.info("Modeling complete.")


if __name__ == "__main__":
    logging.info("--- Phase 3: Model Building Started ---")
    build_models(FEATURES_DATA_FILE)
    logging.info("--- Phase 3: Model Building Finished ---")
