# wifi_scanner.py

import subprocess
import re
import csv
import os
import time
import logging
from datetime import datetime

# --- Configuration ---
CSV_FILE = 'wifi_data.csv'
# Define the headers for our CSV file based on your requirements
CSV_HEADERS = [
    'timestamp',
    'ssid',
    'bssid',
    'signal_strength_dbm',
    'channel',
    'frequency_band',
    'security_type',
    'location_label'
]

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)


# --- Helper Functions ---

def find_wifi_interface():
    """
    Find the first available wireless network interface (e.g., wlan0, wlp3s0).
    Uses the 'iw dev' command.
    """
    try:
        # Run 'iw dev' and capture its output
        result = subprocess.run(
            ['iw', 'dev'],
            capture_output=True,
            text=True,
            check=True
        )

        # Use regex to find the interface name
        # Looks for 'Interface wlan0' or 'Interface wlp2s0', etc.
        match = re.search(r'Interface\s+([a-zA-Z0-9]+)', result.stdout)

        if match:
            interface = match.group(1)
            logging.info(f"Found WiFi interface: {interface}")
            return interface
        else:
            logging.error("Could not find a WiFi interface. 'iw dev' output:\n" + result.stdout)
            return None
    except FileNotFoundError:
        logging.error("'iw' command not found. Please ensure 'iw' is installed ('sudo apt install iw').")
        return None
    except subprocess.CalledProcessError as e:
        logging.error(f"Error running 'iw dev': {e.stderr}")
        return None


def parse_security_type(cell_text):
    """
    Parses the 'iwlist' output block for a single network to determine security.
    """
    if "Encryption key:off" in cell_text:
        return "Open"

    security_types = []
    if "WPA2" in cell_text or "RSN" in cell_text:
        security_types.append("WPA2")
    elif "WPA" in cell_text:
        security_types.append("WPA")

    if "PSK" in cell_text:
        security_types.append("PSK")
    elif "802.1x" in cell_text:
        security_types.append("Enterprise")

    if not security_types:
        if "Encryption key:on" in cell_text:
            return "WEP"  # Likely WEP if key is on but no WPA/WPA2
        else:
            return "Unknown"

    return " ".join(security_types)


def parse_iwlist_output(output, location_label):
    """
    Parses the raw text output from 'iwlist scan' into a list of dictionaries.
    """
    networks = []
    # Split the output into blocks, each representing a "Cell"
    cells = output.split('Cell ')

    # Regex patterns to extract data
    bssid_re = re.compile(r'Address: ([\da-fA-F:]{17})')
    channel_re = re.compile(r'Channel:(\d+)')
    freq_re = re.compile(r'Frequency:([\d\.]+) (GHz)')
    signal_re = re.compile(r'Signal level=([-\d]+) dBm')
    ssid_re = re.compile(r'ESSID:"(.*)"')

    for cell in cells[1:]:  # Skip the first split (which is preamble)
        try:
            timestamp = datetime.now().isoformat()

            # Extract data using regex
            bssid_match = bssid_re.search(cell)
            channel_match = channel_re.search(cell)
            freq_match = freq_re.search(cell)
            signal_match = signal_re.search(cell)
            ssid_match = ssid_re.search(cell)

            # --- Data Validation ---
            # We must have BSSID, Signal, and Channel to be a valid entry
            if not (bssid_match and signal_match and channel_match):
                logging.warning(f"Skipping cell with missing core data (BSSID, Signal, or Channel).")
                continue

            # Get data or set to None if not found
            bssid = bssid_match.group(1).lower()
            signal_strength_dbm = int(signal_match.group(1))
            channel = int(channel_match.group(1))

            # SSID can be hidden. Unescape quotes and backslashes.
            ssid_raw = ssid_match.group(1) if ssid_match and ssid_match.group(1) else "<hidden_ssid>"
            ssid = ssid_raw.replace(r'\"', '"').replace(r'\\', '\\')

            # Determine Frequency Band
            frequency_band = "Unknown"
            if freq_match:
                freq = float(freq_match.group(1))
                if 2.4 <= freq < 2.5:
                    frequency_band = "2.4GHz"
                elif 5.0 <= freq < 6.0:
                    frequency_band = "5GHz"
            elif 1 <= channel <= 14:
                frequency_band = "2.4GHz"
            elif channel > 14:
                frequency_band = "5GHz"

            # Determine Security
            security_type = parse_security_type(cell)

            # --- Data Validation Check ---
            if not (-100 <= signal_strength_dbm <= -10):
                logging.warning(f"Invalid signal {signal_strength_dbm}dBm for {bssid}. Skipping.")
                continue

            network_data = {
                'timestamp': timestamp,
                'ssid': ssid,
                'bssid': bssid,
                'signal_strength_dbm': signal_strength_dbm,
                'channel': channel,
                'frequency_band': frequency_band,
                'security_type': security_type,
                'location_label': location_label
            }
            networks.append(network_data)

        except Exception as e:
            logging.error(f"Error parsing cell: {e}\nCell Data:\n{cell[:200]}...")

    return networks


def write_to_csv(data_list):
    """
    Writes a list of network data dictionaries to the CSV file.
    Creates the file and writes headers if it doesn't exist.
    """
    file_exists = os.path.isfile(CSV_FILE)

    try:
        with open(CSV_FILE, 'a', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=CSV_HEADERS)

            if not file_exists:
                writer.writeheader()  # Write headers only if file is new

            writer.writerows(data_list)

    except IOError as e:
        logging.error(f"Could not write to CSV file {CSV_FILE}: {e}")


# --- Main Execution ---

def main():
    """
    Main function to run the WiFi scanner.
    """
    logging.info("--- WiFi Signal Analyzer - Data Collection ---")

    # --- Step 1: Get User Input ---
    location_label = input(
        "Enter a location label (e.g., 'living_room', 'office', 'kitchen'): ").strip().lower().replace(" ", "_")
    if not location_label:
        logging.error("Location label cannot be empty.")
        return

    try:
        scan_interval = int(input("Enter scan interval in seconds (e.g., 10): "))
        if scan_interval <= 0:
            raise ValueError
    except ValueError:
        logging.error("Invalid interval. Please enter a positive number.")
        return

    logging.info(f"Starting scans at location '{location_label}' every {scan_interval} seconds.")
    logging.info("Press Ctrl+C to stop.")

    # --- Step 2: Find WiFi Interface ---
    interface = find_wifi_interface()
    if not interface:
        logging.error("Could not find a WiFi interface. Exiting.")
        return

    # --- Step 3: Check/Create CSV ---
    if not os.path.isfile(CSV_FILE):
        logging.info(f"Creating new data file: {CSV_FILE}")
        write_to_csv([])  # Creates file with headers
    else:
        logging.info(f"Appending data to existing file: {CSV_FILE}")

    # --- Step 4: Main Scanning Loop ---
    try:
        while True:
            logging.info("Scanning for WiFi networks...")

            # Build the scan command
            scan_command = ['sudo', 'iwlist', interface, 'scan']

            try:
                # Run the scan command
                scan_result = subprocess.run(
                    scan_command,
                    capture_output=True,
                    text=True,
                    check=True,
                    timeout=10  # 10-second timeout for the scan
                )

                scan_output = scan_result.stdout

                # Check for common scan failures
                if "No scan results" in scan_output:
                    logging.warning("No networks found in this scan.")
                    continue
                if "Interface doesn't support scanning" in scan_output:
                    logging.error(f"Interface {interface} does not support scanning.")
                    break

                # Parse the raw output
                networks_found = parse_iwlist_output(scan_output, location_label)

                if networks_found:
                    # Write the data to our CSV
                    write_to_csv(networks_found)
                    logging.info(f"Scan complete. Found and logged {len(networks_found)} networks.")
                else:
                    logging.warning("Scan ran but no networks were successfully parsed.")

            except subprocess.CalledProcessError as e:
                logging.error(f"Error running 'iwlist': {e.stderr}")
                if "Operation not permitted" in e.stderr:
                    logging.critical("CRITICAL: Script must be run with 'sudo'.")
                    logging.critical("Try: 'sudo python3 wifi_scanner.py'")
                    break
            except subprocess.TimeoutExpired:
                logging.warning("Scan command timed out. Retrying...")
            except Exception as e:
                logging.error(f"An unexpected error occurred during the scan: {e}")

            # Wait for the next interval
            logging.info(f"Waiting {scan_interval} seconds for next scan...")
            time.sleep(scan_interval)

    except KeyboardInterrupt:
        logging.info("\nScan stopped by user. Exiting.")
    except Exception as e:
        logging.error(f"A critical error occurred: {e}")


if __name__ == "__main__":
    # Check for root permissions
    if os.geteuid() != 0:
        logging.warning("This script requires 'sudo' to run 'iwlist scan'.")
        logging.warning("Please run as: 'sudo python3 wifi_scanner.py'")
        # We don't exit, as the subprocess check will catch it,
        # but this warning is helpful.

    main()

