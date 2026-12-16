import os
import shutil
import time
import joblib
import pandas as pd

INCOMING_DIR = "incoming_data"
PROCESSED_DIR = "processed_archive"
MODEL_PATH = os.path.join("outputs", "rul_model_ALL.pkl")


def process_new_telemetry_file(filepath: str, artifact: dict):
    """Ingest newly arrived raw sensor telemetry, run RUL inference, and export dispatch alerts."""
    filename = os.path.basename(filepath)
    print(f"\n[NEW TELEMETRY DETECTED] Processing '{filename}'...")

    index_cols = ['unit_id', 'time_cycles']
    setting_cols = ['op_setting_1', 'op_setting_2', 'op_setting_3']
    sensor_cols = [f's_{i}' for i in range(1, 22)]
    col_names = index_cols + setting_cols + sensor_cols

    raw_df = pd.read_csv(filepath, sep=r'\s+', header=None, names=col_names)

    model = artifact['model']
    feature_cols = artifact['features']
    active_sensors = artifact['active_sensors']
    safety_buffer = artifact['safety_buffer']

    # Compute rolling degradation features per unit
    df_feat = raw_df.copy()
    grouped = df_feat.groupby('unit_id')
    for s in active_sensors:
        df_feat[f'{s}_roll_mean'] = grouped[s].transform(lambda x: x.rolling(window=10, min_periods=1).mean())
        df_feat[f'{s}_roll_std'] = grouped[s].transform(lambda x: x.rolling(window=10, min_periods=1).std().fillna(0))
        df_feat[f'{s}_delta'] = df_feat[s] - df_feat[f'{s}_roll_mean']

    # Evaluate latest recorded cycle for every engine in the batch
    latest_readings = df_feat.groupby('unit_id').last().reset_index()
    latest_readings['Predicted_RUL'] = model.predict(latest_readings[feature_cols])
    latest_readings['Safe_RUL'] = (latest_readings['Predicted_RUL'] - safety_buffer).clip(lower=0)

    def get_status(row):
        if row['Predicted_RUL'] <= 25 or row['Safe_RUL'] <= 10:
            return '🔴 RED - CRITICAL'
        elif row['Predicted_RUL'] <= 60:
            return '🟡 YELLOW - SCHEDULE'
        return '🟢 GREEN - HEALTHY'

    latest_readings['Alert_Status'] = latest_readings.apply(get_status, axis=1)

    # Export automated dispatch report and display critical units
    report_name = f"dispatch_{os.path.splitext(filename)[0]}.csv"
    report_path = os.path.join("outputs", report_name)
    dispatch = latest_readings[
        ['unit_id', 'time_cycles', 'Predicted_RUL', 'Safe_RUL', 'Alert_Status']
    ].sort_values('Predicted_RUL')
    dispatch.to_csv(report_path, index=False)

    counts = dispatch['Alert_Status'].value_counts()
    print(f"[INFERENCE COMPLETE] {len(dispatch)} engines scanned -> "
          f"{counts.get('🔴 RED - CRITICAL', 0)} RED | "
          f"{counts.get('🟡 YELLOW - SCHEDULE', 0)} YELLOW | "
          f"{counts.get('🟢 GREEN - HEALTHY', 0)} GREEN")

    critical_units = dispatch[dispatch['Alert_Status'] == '🔴 RED - CRITICAL']
    if not critical_units.empty:
        print("\n⚠️  IMMEDIATE ACTION REQUIRED (CRITICAL UNITS):")
        print(critical_units.head(5).to_string(index=False, float_format=lambda x: f"{x:.1f}"))

    print(f"\n[SAVED] Dispatch work order exported to '{report_path}'")

    # Archive processed raw file to prevent duplicate processing
    shutil.move(filepath, os.path.join(PROCESSED_DIR, filename))
    print(f"[ARCHIVED] Moved raw file to '{PROCESSED_DIR}/{filename}'\n" + "-" * 55)


def start_watcher(poll_interval: float = 2.0):
    """Continuously monitor incoming_data/ for new raw telemetry logs."""
    os.makedirs(INCOMING_DIR, exist_ok=True)
    os.makedirs(PROCESSED_DIR, exist_ok=True)

    artifact = joblib.load(MODEL_PATH)
    print("=" * 55)
    print(f"AUTOMATED RUL WATCHER ONLINE (MODEL: {artifact.get('dataset_id', 'ALL')})")
    print(f"Monitoring folder: '{os.path.abspath(INCOMING_DIR)}'")
    print("Drop any raw C-MAPSS .txt sensor file into 'incoming_data/'...")
    print("Press Ctrl + C in terminal to stop the service.")
    print("=" * 55)

    while True:
        files = [f for f in os.listdir(INCOMING_DIR) if f.endswith('.txt')]
        for file in files:
            full_path = os.path.join(INCOMING_DIR, file)
            try:
                time.sleep(0.5)
                process_new_telemetry_file(full_path, artifact)
            except (FileNotFoundError, PermissionError):
                # File is still being written or locked by sender; retry on next poll cycle
                continue
        time.sleep(poll_interval)


if __name__ == "__main__":
    start_watcher()
    