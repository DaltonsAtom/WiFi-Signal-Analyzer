# visualizations.py

import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import logging
import os
import numpy as np

# --- Configuration ---
FEATURES_DATA_FILE = 'wifi_data_features.csv'
VISUALIZATIONS_DIR = 'visualizations'

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)


def load_data(input_file):
    """Loads and validates the features data file."""
    logging.info(f"Loading data from {input_file}...")
    if not os.path.exists(input_file):
        logging.error(f"Input file not found: {input_file}. Please run feature_engineering.py first.")
        return None
    try:
        df = pd.read_csv(input_file, parse_dates=['timestamp'])
        logging.info(f"Loaded {df.shape[0]} rows.")
        if df.empty:
            logging.warning("Data file is empty. Skipping visualizations.")
            return None
        return df
    except Exception as e:
        logging.error(f"Error loading CSV: {e}")
        return None


def create_3d_channel_distribution(df, output_dir):
    """
    Creates a 3D bar chart showing network count and avg. signal
    by channel and frequency band.
    """
    logging.info("Generating 1: 3D Channel Distribution Plot...")

    # We need to aggregate data to get a 'height' for the 3D bars.
    # Let's group by channel and band, then count networks and get avg signal.
    agg_df = df.groupby(['channel', 'frequency_band']).agg(
        network_count=('ssid', 'nunique'),
        average_signal_dbm=('signal_strength_dbm', 'mean')
    ).reset_index()

    agg_df['average_signal_dbm'] = round(agg_df['average_signal_dbm'], 1)

    fig = go.Figure()

    # Plot 3D bars for 2.4GHz
    df_2_4 = agg_df[agg_df['frequency_band'] == '2.4GHz']
    fig.add_trace(go.Bar(
        x=df_2_4['channel'],
        y=df_2_4['network_count'],
        name='2.4GHz Networks',
        marker_color='blue',
        customdata=df_2_4['average_signal_dbm'],
        hovertemplate="<b>Channel: %{x}</b><br>Network Count: %{y}<br>Avg. Signal: %{customdata} dBm<extra></extra>"
    ))

    # Plot 3D bars for 5GHz
    df_5_0 = agg_df[agg_df['frequency_band'] == '5GHz']
    fig.add_trace(go.Bar(
        x=df_5_0['channel'],
        y=df_5_0['network_count'],
        name='5GHz Networks',
        marker_color='red',
        customdata=df_5_0['average_signal_dbm'],
        hovertemplate="<b>Channel: %{x}</b><br>Network Count: %{y}<br>Avg. Signal: %{customdata} dBm<extra></extra>"
    ))

    fig.update_layout(
        title='3D Network Distribution by Channel (Channel Congestion)',
        scene=dict(
            xaxis_title='Channel Number',
            yaxis_title='Frequency Band (as color)',
            zaxis_title='Network Count'
        ),
        # This isn't a true 3D plot, but a 3D-styled bar chart.
        # Let's make it a 2D bar chart and use color for the 3rd dim (avg signal)
        # Re-doing as a proper 2D heatmap-style bar chart (better than 3D bar)
    )

    # --- A better approach: 2D Heatmap-style Bar Chart ---
    # The 3D bar was complex. A 2D bar chart where color = avg signal is better.

    fig = px.bar(
        agg_df,
        x='channel',
        y='network_count',
        color='average_signal_dbm',
        facet_row='frequency_band',
        color_continuous_scale='RdYlGn_r',  # Red (bad) to Green (good)
        title='Channel Distribution & Average Signal Strength',
        labels={
            'channel': 'Channel Number',
            'network_count': 'Number of Unique Networks Seen',
            'average_signal_dbm': 'Avg. Signal (dBm)',
            'frequency_band': 'Frequency Band'
        },
        hover_data={
            'channel': True,
            'network_count': True,
            'average_signal_dbm': ':.1f',  # Format to 1 decimal
            'frequency_band': True
        }
    )

    fig.update_xaxes(type='category')  # Treat channels as categories
    fig.update_layout(
        legend_title='Avg. Signal (dBm)',
        height=600
    )

    filepath = os.path.join(output_dir, '1_channel_distribution.html')
    fig.write_html(filepath)
    logging.info(f"Saved: {filepath}")


def create_signal_over_time_line(df, output_dir):
    """
    Creates an interactive line graph of signal strength over time
    for multiple networks.
    """
    logging.info("Generating 2: Signal Strength Over Time Plot...")

    # We need a unique identifier for each network
    df['network_id'] = df['ssid'] + ' (' + df['bssid'] + ')'

    # Let's find the top 10 most frequently seen networks
    top_10_networks = df['network_id'].value_counts().head(10).index
    df_top_10 = df[df['network_id'].isin(top_10_networks)]

    if df_top_10.empty:
        logging.warning("Not enough data to plot signal over time. Using all data.")
        df_top_10 = df

    fig = px.line(
        df_top_10,
        x='timestamp',
        y='signal_strength_dbm',
        color='network_id',
        title='Signal Strength Over Time (Top 10 Networks)',
        labels={
            'timestamp': 'Time',
            'signal_strength_dbm': 'Signal Strength (dBm)',
            'network_id': 'Network (SSID + BSSID)'
        },
        markers=True,
    )

    fig.update_layout(
        hovermode="x unified"
    )

    filepath = os.path.join(output_dir, '2_signal_over_time.html')
    fig.write_html(filepath)
    logging.info(f"Saved: {filepath}")


def create_location_heatmap(df, output_dir):
    """
    Creates a heatmap of average signal strength by location and network.
    """
    logging.info("Generating 3: Location Heatmap...")

    # Pivot table: locations on y-axis, networks on x-axis
    # We'll use SSID as the network identifier for a cleaner chart
    heatmap_data = df.groupby(['location_label', 'ssid'])['signal_strength_dbm'].mean().reset_index()

    # Get top 20 SSIDs for clarity
    top_20_ssids = df['ssid'].value_counts().head(20).index
    heatmap_data = heatmap_data[heatmap_data['ssid'].isin(top_20_ssids)]

    if heatmap_data.empty or heatmap_data.shape[0] < 2:
        logging.warning("Not enough diverse data for a heatmap. Skipping.")
        return

    fig = px.imshow(
        heatmap_data.pivot(index='location_label', columns='ssid', values='signal_strength_dbm'),
        title='Average Signal Strength (dBm) by Location and Network',
        labels=dict(x="Network SSID", y="Location", color="Avg. Signal (dBm)"),
        color_continuous_scale='RdYlGn_r',  # Red (bad) to Green (good)
        aspect="auto"
    )

    fig.update_xaxes(side="bottom")

    filepath = os.path.join(output_dir, '3_location_heatmap.html')
    fig.write_html(filepath)
    logging.info(f"Saved: {filepath}")


def create_network_radar_chart(df, output_dir):
    """
    Creates a radar chart to compare key metrics for top networks.
    """
    logging.info("Generating 4: Network Comparison Radar Chart...")

    # We need to aggregate data for the radar chart
    # Let's compare the top 5 SSIDs
    top_5_ssids = df['ssid'].value_counts().head(5).index
    df_top_5 = df[df['ssid'].isin(top_5_ssids)]

    if df_top_5.empty:
        logging.warning("Not enough data for radar chart. Skipping.")
        return

    # Normalize metrics for radar chart (0 to 1 scale)
    radar_agg = df_top_5.groupby('ssid').agg(
        avg_signal=('signal_strength_dbm', 'mean'),
        stability=('signal_stability_std', 'mean'),
        congestion=('channel_congestion', 'mean')
    ).reset_index()

    # Normalize
    # Avg Signal: Higher is better (so (x - min) / (max - min))
    radar_agg['signal_norm'] = (radar_agg['avg_signal'] - radar_agg['avg_signal'].min()) / \
                               (radar_agg['avg_signal'].max() - radar_agg['avg_signal'].min())

    # Stability: Lower is better (so 1 - (x - min) / (max - min))
    radar_agg['stability_norm'] = 1 - (radar_agg['stability'] - radar_agg['stability'].min()) / \
                                  (radar_agg['stability'].max() - radar_agg['stability'].min())

    # Congestion: Lower is better (so 1 - (x - min) / (max - min))
    # Handle case where all values are the same (e.g., all 1)
    if (radar_agg['congestion'].max() - radar_agg['congestion'].min()) == 0:
        radar_agg['congestion_norm'] = 1.0
    else:
        radar_agg['congestion_norm'] = 1 - (radar_agg['congestion'] - radar_agg['congestion'].min()) / \
                                       (radar_agg['congestion'].max() - radar_agg['congestion'].min())

    # Our categories for the radar chart
    categories = ['Average Signal', 'Signal Stability', 'Low Congestion']

    fig = go.Figure()

    for i, row in radar_agg.iterrows():
        fig.add_trace(go.Scatterpolar(
            r=[row['signal_norm'], row['stability_norm'], row['congestion_norm']],
            theta=categories,
            fill='toself',
            name=row['ssid']
        ))

    fig.update_layout(
        polar=dict(
            radialaxis=dict(
                visible=True,
                range=[0, 1]
            )
        ),
        title='Network Comparison Radar Chart (Top 5 SSIDs)',
        showlegend=True
    )

    filepath = os.path.join(output_dir, '4_network_radar_chart.html')
    fig.write_html(filepath)
    logging.info(f"Saved: {filepath}")


def main():
    """Main function to run all visualization creations."""
    logging.info("--- Phase 4: Interactive Visualization Started ---")

    df = load_data(FEATURES_DATA_FILE)

    if df is not None:
        # Create visualizations directory if it doesn't exist
        os.makedirs(VISUALIZATIONS_DIR, exist_ok=True)

        # --- Generate All 4 Visualizations ---
        create_3d_channel_distribution(df, VISUALIZATIONS_DIR)
        create_signal_over_time_line(df, VISUALIZATIONS_DIR)
        create_location_heatmap(df, VISUALIZATIONS_DIR)
        create_network_radar_chart(df, VISUALIZATIONS_DIR)

        logging.info("All interactive visualizations saved to HTML files.")

    logging.info("--- Phase 4: Interactive Visualization Finished ---")


if __name__ == "__main__":
    main()

