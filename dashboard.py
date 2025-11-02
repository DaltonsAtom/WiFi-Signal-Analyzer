import dash
from dash import dcc, html, Input, Output, State
import dash_bootstrap_components as dbc
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
import joblib
import os
import logging
from io import StringIO  # <-- ADDED THIS IMPORT

# --- Configuration & Logging ---
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
DATA_FILE = 'wifi_data_features.csv'
REG_MODEL_FILE = 'models/signal_predictor.joblib'
CLASS_MODEL_FILE = 'models/quality_classifier.joblib'
CLASS_ENCODER_FILE = 'models/quality_label_encoder.joblib'


# --- Load Data ---
def load_data(filepath=DATA_FILE):
    """
    Loads the feature-rich data from the CSV file.
    """
    if not os.path.exists(filepath):
        logging.error(f"Data file not found: {filepath}")
        # Create an empty DataFrame with expected columns to prevent dashboard from crashing
        return pd.DataFrame(columns=[
            'timestamp', 'ssid', 'bssid', 'signal_strength_dbm', 'channel',
            'frequency_band', 'security_type', 'location_label',
            'signal_quality', 'channel_congestion', 'signal_stability_std'
        ])
    try:
        df = pd.read_csv(filepath)
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        # Create a combined SSID + BSSID for uniqueness in plots
        df['network_id'] = df['ssid'] + ' (' + df['bssid'] + ')'
        return df
    except Exception as e:
        logging.error(f"Error loading data: {e}")
        return pd.DataFrame()  # Return empty frame on error


# --- Load Models ---
def load_models():
    """
    Loads the trained regression and classification models.
    """
    try:
        reg_model = joblib.load(REG_MODEL_FILE)
        logging.info("Successfully loaded regression model.")
    except Exception as e:
        logging.warning(f"Could not load regression model: {e}")
        reg_model = None

    try:
        class_model = joblib.load(CLASS_MODEL_FILE)
        label_encoder = joblib.load(CLASS_ENCODER_FILE)
        logging.info("Successfully loaded classification model and label encoder.")
    except Exception as e:
        logging.warning(f"Could not load classification model: {e}")
        class_model, label_encoder = None, None

    return reg_model, class_model, label_encoder


# --- Initialize App and Load Data/Models ---
df = load_data()
reg_model, class_model, label_encoder = load_models()
app = dash.Dash(__name__, external_stylesheets=[dbc.themes.BOOTSTRAP])
app.title = "WiFi Signal Analyzer"


# --- Helper Functions for Recommendations ---
def get_recommendations(data):
    """
    Generates dynamic recommendations based on the loaded data.
    """
    if data.empty:
        return {
            'most_congested_channel': "N/A",
            'strongest_network': "N/A",
            'most_stable_network': "N/A",
        }

    try:
        # 1. Most Congested Channel (using channel_congestion)
        # We group by channel and band, then find the one with the highest *average* congestion
        congested = data.groupby(['channel', 'frequency_band'])['channel_congestion'].mean().idxmax()
        congested_count = data[data['channel'] == congested[0]]['bssid'].nunique()
        congested_str = f"{congested[0]} ({congested[1]}) with {congested_count} networks. Avoid this channel if possible."
    except Exception:
        congested_str = "N/A (Not enough data)"

    try:
        # 2. Strongest Network
        strongest_idx = data.groupby('ssid')['signal_strength_dbm'].mean().idxmax()
        strongest_val = data.groupby('ssid')['signal_strength_dbm'].mean().max()
        strongest_str = f"{strongest_idx} has the best average signal ({strongest_val:.1f} dBm) in this view."
    except Exception:
        strongest_str = "N/A (Not enough data)"

    try:
        # 3. Most Stable Network
        # We want the network with the *lowest* stability standard deviation
        stable_idx = data.groupby('ssid')['signal_stability_std'].mean().idxmin()
        stable_val = data.groupby('ssid')['signal_stability_std'].mean().min()
        stable_str = f"{stable_idx} shows the most stable signal (lowest fluctuation)."
    except Exception:
        stable_str = "N/A (Not enough data)"

    return {
        'most_congested_channel': congested_str,
        'strongest_network': strongest_str,
        'most_stable_network': stable_str,
    }


# --- Dashboard Layout ---
app.layout = dbc.Container(fluid=True, children=[

    # Hidden data store
    dcc.Store(id='data-store', data=df.to_json(date_format='iso', orient='split')),

    # --- Header ---
    dbc.Row(
        dbc.Col(
            html.H1("WiFi Signal Analyzer Dashboard", className="text-center text-primary, mb-4"),
            width=12
        ),
        className="pt-4"
    ),

    # --- Filters ---
    dbc.Row(
        dbc.Card(
            dbc.CardBody([
                dbc.Row([
                    dbc.Col([
                        html.H5("Filters", className="card-title"),
                        html.Label("Select Location:"),
                        dcc.Dropdown(
                            id='location-filter',
                            options=[{'label': loc, 'value': loc} for loc in df['location_label'].unique()],
                            value=df['location_label'].unique().tolist(),
                            multi=True,
                            placeholder="All Locations"
                        ),
                    ], width=4),
                    dbc.Col([
                        html.H5("Refresh Data", className="card-title"),
                        html.P("Relaunch this script to scan for new data.", className="card-text"),
                        dbc.Button("Refresh Dashboard", id="refresh-button", color="primary", n_clicks=0,
                                   className="mt-3"),
                    ], width=4, className="text-center"),
                ])
            ]),
            className="mb-4"
        )
    ),

    # --- Row 1: Time Series & Channel Distribution ---
    dbc.Row([
        dbc.Col(dbc.Card([
            dbc.CardHeader("Signal Strength Over Time (Top 10 Networks)"),
            dbc.CardBody(dcc.Graph(id='signal-time-chart'))
        ]), width=7),

        dbc.Col(dbc.Card([
            dbc.CardHeader("Channel Distribution & Average Signal Strength"),
            dbc.CardBody(dcc.Graph(id='channel-dist-chart'))
        ]), width=5),
    ], className="mb-4"),

    # --- Row 2: Heatmap & Radar Chart ---
    dbc.Row([
        dbc.Col(dbc.Card([
            dbc.CardHeader("Average Signal Strength (dBm) by Location and Network"),
            dbc.CardBody(dcc.Graph(id='location-heatmap'))
        ]), width=7),

        dbc.Col(dbc.Card([
            dbc.CardHeader("Network Comparison Radar Chart (Top 5 SSIDs)"),
            dbc.CardBody(dcc.Graph(id='network-radar-chart'))
        ]), width=5),
    ], className="mb-4"),

    # --- Row 3: Predictions & Recommendations ---
    dbc.Row([
        # --- Prediction Column ---
        dbc.Col(dbc.Card([
            dbc.CardHeader("Predict Signal Quality"),
            dbc.CardBody([
                dbc.Alert(
                    "Note: This model uses features that are an abstraction of signal strength. "
                    "Its 100% accuracy in testing is due to 'target leakage', a common data science concept.",
                    color="warning"
                ),
                html.Label("Signal Strength (e.g., -55)"),
                dbc.Input(id='pred-signal', type='number', value=-55),

                html.Label("Channel Congestion (e.g., 1)"),
                dbc.Input(id='pred-congestion', type='number', value=1),

                html.Label("Signal Stability (Std Dev) (e.g., 3.5)"),
                dbc.Input(id='pred-stability', type='number', value=3.5, step=0.1),

                dbc.Button("Predict", id='predict-button', color="success", className="mt-3"),
                html.H5(id='prediction-output', className="mt-3")
            ])
        ]), width=5),

        # --- Recommendations Column ---
        dbc.Col(dbc.Card([
            dbc.CardHeader("Data-Driven Recommendations"),
            dbc.CardBody([
                html.Ul([
                    html.Li([html.Strong("Most Congested Channel: "), html.Span(id='rec-congested')]),
                    html.Li([html.Strong("Strongest Network: "), html.Span(id='rec-strongest')]),
                    html.Li([html.Strong("Most Stable Network: "), html.Span(id='rec-stable')]),
                ])
            ])
        ]), width=7),
    ], className="mb-4")
])


# --- Callbacks ---

@app.callback(
    Output('data-store', 'data'),
    Input('refresh-button', 'n_clicks')
)
def refresh_data(n_clicks):
    """
    Reloads the data from the CSV file when the refresh button is clicked.
    """
    logging.info("Dashboard refresh triggered. Reloading data...")
    df_refreshed = load_data()
    return df_refreshed.to_json(date_format='iso', orient='split')


@app.callback(
    [
        Output('signal-time-chart', 'figure'),
        Output('channel-dist-chart', 'figure'),
        Output('location-heatmap', 'figure'),
        Output('network-radar-chart', 'figure'),
        Output('rec-congested', 'children'),
        Output('rec-strongest', 'children'),
        Output('rec-stable', 'children')
    ],
    [
        Input('data-store', 'data'),
        Input('location-filter', 'value')
    ]
)
def update_graphs(json_data, selected_locations):
    """
    Main callback to update all visualizations based on the data store and filters.
    """
    # Read the data from the hidden dcc.Store
    df = pd.read_json(StringIO(json_data), orient='split')  # <-- APPLIED FIX HERE

    if df.empty:
        logging.warning("Data is empty, cannot generate plots.")
        # Return empty figures to prevent crashes
        return go.Figure(), go.Figure(), go.Figure(), go.Figure(), "N/A", "N/A", "N/A"

    # Apply location filter
    if selected_locations:
        dff = df[df['location_label'].isin(selected_locations)].copy()
    else:
        dff = df.copy()  # Use all data if filter is empty

    if dff.empty:
        logging.warning("No data for selected filter. Displaying empty plots.")
        return go.Figure(), go.Figure(), go.Figure(), go.Figure(), "N/A", "N/A", "N/A"

    # --- Generate Recommendations ---
    recs = get_recommendations(dff)

    # --- Plot 1: Signal Strength Over Time ---
    # Find top 10 most "seen" networks
    top_10_networks = dff['network_id'].value_counts().nlargest(10).index
    dff_top10 = dff[dff['network_id'].isin(top_10_networks)]

    fig_time = px.line(
        dff_top10,
        x='timestamp',
        y='signal_strength_dbm',
        color='network_id',
        title="Signal Strength Over Time (Top 10 Networks)",
        labels={'signal_strength_dbm': 'Signal Strength (dBm)', 'timestamp': 'Time',
                'network_id': 'Network (SSID + BSSID)'}
    )
    fig_time.update_layout(legend_title_text='Network')

    # --- Plot 2: 3D Channel Distribution ---
    # We need to aggregate first
    channel_data = dff.groupby(['channel', 'frequency_band']).agg(
        avg_signal=('signal_strength_dbm', 'mean'),
        num_networks=('bssid', 'nunique')
    ).reset_index()

    fig_channel = px.bar(
        channel_data,
        x='channel',
        y='num_networks',
        color='avg_signal',
        facet_row='frequency_band',
        title='Channel Distribution & Average Signal Strength',
        labels={'num_networks': 'Number of Unique Networks Seen', 'avg_signal': 'Avg. Signal (dBm)',
                'channel': 'Channel Number'},
        color_continuous_scale='RdYlGn',
        range_color=[-90, -50]
    )
    fig_channel.update_layout(xaxis_type='category')  # Treat channels as categories

    # --- Plot 3: Location Heatmap ---
    heatmap_data = dff.groupby(['location_label', 'ssid'])['signal_strength_dbm'].mean().reset_index()
    fig_heatmap = px.imshow(
        heatmap_data.pivot(index='location_label', columns='ssid', values='signal_strength_dbm'),
        labels=dict(x="Network SSID", y="Location", color="Avg. Signal (dBm)"),
        x=heatmap_data['ssid'].unique(),
        y=heatmap_data['location_label'].unique(),
        text_auto=False,  # <-- CHANGED THIS from True to False
        aspect="auto",
        color_continuous_scale='RdYlGn',
        range_color=[-90, -50],
        title="Average Signal Strength (dBm) by Location and Network"
    )
    fig_heatmap.update_xaxes(tickangle=-45)  # <-- ADDED THIS to rotate labels

    # --- Plot 4: Network Comparison Radar Chart ---
    # Aggregate data for radar
    top_5_ssids = dff['ssid'].value_counts().nlargest(5).index
    dff_top5 = dff[dff['ssid'].isin(top_5_ssids)]

    radar_data = dff_top5.groupby('ssid').agg(
        Average_Signal=('signal_strength_dbm', 'mean'),
        Signal_Stability=('signal_stability_std', 'mean'),
        Congestion=('channel_congestion', 'mean')
    ).reset_index()

    # Normalize data for radar (0 to 1)
    # For Signal: Higher is better (normalize -90 to -30)
    radar_data['Average Signal'] = (radar_data['Average_Signal'] - (-90)) / ((-30) - (-90))

    # Check for division by zero if all values are the same
    stability_range = radar_data['Signal_Stability'].max() - radar_data['Signal_Stability'].min()
    congestion_range = radar_data['Congestion'].max() - radar_data['Congestion'].min()

    # For Stability: Lower std is better (invert)
    if stability_range == 0:
        radar_data['Signal Stability'] = 1.0
    else:
        radar_data['Signal Stability'] = 1 - (
                    radar_data['Signal_Stability'] - radar_data['Signal_Stability'].min()) / stability_range

    # For Congestion: Lower is better (invert)
    if congestion_range == 0:
        radar_data['Low Congestion'] = 1.0
    else:
        radar_data['Low Congestion'] = 1 - (
                    radar_data['Congestion'] - radar_data['Congestion'].min()) / congestion_range

    radar_data = radar_data.fillna(0)  # Handle any NaNs from normalization

    fig_radar = go.Figure()
    categories = ['Average Signal', 'Signal Stability', 'Low Congestion']

    for i, row in radar_data.iterrows():
        fig_radar.add_trace(go.Scatterpolar(
            r=[row['Average Signal'], row['Signal Stability'], row['Low Congestion']],
            theta=categories,
            fill='toself',
            name=row['ssid']
        ))

    fig_radar.update_layout(
        polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
        showlegend=True,
        title="Network Comparison Radar Chart (Top 5 SSIDs)"
    )

    return fig_time, fig_channel, fig_heatmap, fig_radar, recs['most_congested_channel'], recs['strongest_network'], \
    recs['most_stable_network']


@app.callback(
    Output('prediction-output', 'children'),
    Input('predict-button', 'n_clicks'),
    [
        State('pred-signal', 'value'),
        State('pred-congestion', 'value'),
        State('pred-stability', 'value')
    ]
)
def predict_quality(n_clicks, signal, congestion, stability):
    """
    Predicts the signal quality based on user inputs.
    """
    if n_clicks is None or n_clicks == 0:
        return ""

    if class_model is None or label_encoder is None:
        return "Prediction Error: Model not loaded."

    if any(v is None for v in [signal, congestion, stability]):
        return "Prediction Error: Please fill all fields."

    try:
        # Create a DataFrame for the model
        input_data = pd.DataFrame({
            'signal_strength_dbm': [float(signal)],
            'channel_congestion': [float(congestion)],
            'signal_stability_std': [float(stability)]
        })

        # Make prediction
        pred_numeric = class_model.predict(input_data)

        # Inverse transform the label
        pred_label = label_encoder.inverse_transform(pred_numeric)

        return f"Predicted Quality: {pred_label[0]}"

    except Exception as e:
        logging.error(f"Prediction error: {e}")
        return f"Prediction Error: {e}"


# --- Run the App ---
if __name__ == '__main__':
    if not os.path.exists(DATA_FILE):
        logging.critical(f"FATAL: Data file '{DATA_FILE}' not found.")
        logging.critical("Please run the data collection and processing pipeline first.")
    elif df.empty:
        logging.warning("Data file is empty. Dashboard will launch but show no data.")

    logging.info("Starting Dash server...")
    logging.info("Open your browser and go to: http://127.0.0.1:8050/")  # Fixed typo in URL
    app.run(debug=True)  # Use app.run, not app.run_server

