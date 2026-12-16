import argparse
import os
import time
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import GroupShuffleSplit
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import root_mean_squared_error, r2_score


def load_cmapss_data(dataset_id: str, data_dir: str = "."):
    """Load raw C-MAPSS files for a single subset (FD001/FD003) or merged fleet (ALL)."""
    index_cols = ['unit_id', 'time_cycles']
    setting_cols = ['op_setting_1', 'op_setting_2', 'op_setting_3']
    sensor_cols = [f's_{i}' for i in range(1, 22)]
    col_names = index_cols + setting_cols + sensor_cols

    subsets = ["FD001", "FD003"] if dataset_id.upper() == "ALL" else [dataset_id.upper()]
    train_list, test_list, rul_list = [], [], []

    for idx, sub in enumerate(subsets):
        tr = pd.read_csv(os.path.join(data_dir, f'train_{sub}.txt'), sep=r'\s+', header=None, names=col_names)
        te = pd.read_csv(os.path.join(data_dir, f'test_{sub}.txt'), sep=r'\s+', header=None, names=col_names)
        ru = pd.read_csv(os.path.join(data_dir, f'RUL_{sub}.txt'), sep=r'\s+', header=None, names=['RUL'])

        # Offset unit IDs when merging multiple subsets to prevent ID collisions
        tr['unit_id'] += idx * 1000
        te['unit_id'] += idx * 1000

        train_list.append(tr)
        test_list.append(te)
        rul_list.append(ru)

    return (
        pd.concat(train_list, ignore_index=True),
        pd.concat(test_list, ignore_index=True),
        pd.concat(rul_list, ignore_index=True),
        setting_cols,
        sensor_cols
    )


def engineer_features(df: pd.DataFrame, active_sensors: list, window: int = 10) -> pd.DataFrame:
    """Compute rolling mean, rolling standard deviation, and baseline delta per unit."""
    df_feat = df.copy()
    grouped = df_feat.groupby('unit_id')

    for s in active_sensors:
        df_feat[f'{s}_roll_mean'] = grouped[s].transform(
            lambda x: x.rolling(window=window, min_periods=1).mean()
        )
        df_feat[f'{s}_roll_std'] = grouped[s].transform(
            lambda x: x.rolling(window=window, min_periods=1).std().fillna(0)
        )
        df_feat[f'{s}_delta'] = df_feat[s] - df_feat[f'{s}_roll_mean']

    return df_feat


def train_and_evaluate(dataset_id: str, output_dir: str = "outputs", rul_cap: int = 125):
    """Execute preprocessing, group-split training, test evaluation, and fleet triage."""
    dataset_id = dataset_id.upper()
    os.makedirs(output_dir, exist_ok=True)
    train_df, test_df, rul_true, setting_cols, sensor_cols = load_cmapss_data(dataset_id)

    # Filter constant/zero-variance columns strictly using training set statistics
    low_var_cols = [col for col in (setting_cols + sensor_cols) if train_df[col].std() < 1e-4]
    print(f"[{dataset_id}] Dropping {len(low_var_cols)} constant columns: {low_var_cols}")

    train_df = train_df.drop(columns=low_var_cols)
    test_df = test_df.drop(columns=low_var_cols)
    active_sensors = [col for col in sensor_cols if col not in low_var_cols]

    # Formulate piecewise-linear capped RUL target
    max_cycles = train_df.groupby('unit_id')['time_cycles'].max().reset_index()
    max_cycles.columns = ['unit_id', 'max_cycle']
    train_df = train_df.merge(max_cycles, on='unit_id', how='left')
    train_df['RUL'] = (train_df['max_cycle'] - train_df['time_cycles']).clip(upper=rul_cap)
    train_df = train_df.drop(columns=['max_cycle'])

    # Extract rolling degradation features
    train_proc = engineer_features(train_df, active_sensors, window=10)
    test_proc = engineer_features(test_df, active_sensors, window=10)

    exclude_cols = ['unit_id', 'time_cycles', 'RUL']
    feature_cols = [col for col in train_proc.columns if col not in exclude_cols]

    X = train_proc[feature_cols]
    y = train_proc['RUL']
    groups = train_proc['unit_id']

    # Group-aware train/validation split to prevent intra-unit data leakage
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train_idx, val_idx = next(gss.split(X, y, groups))

    rf_model = RandomForestRegressor(
        n_estimators=200,
        max_depth=12,
        min_samples_leaf=5,
        max_features='sqrt',
        random_state=42,
        n_jobs=-1
    )
    rf_model.fit(X.iloc[train_idx], y.iloc[train_idx])

    val_rmse = root_mean_squared_error(y.iloc[val_idx], rf_model.predict(X.iloc[val_idx]))

    # Evaluate on final recorded cycle of each unseen test unit
    test_last = test_proc.groupby('unit_id').last().reset_index()
    y_test_true = rul_true['RUL'].clip(upper=rul_cap).values
    test_preds = rf_model.predict(test_last[feature_cols])

    test_rmse = root_mean_squared_error(y_test_true, test_preds)
    test_r2 = r2_score(y_test_true, test_preds)

    print("\n" + "=" * 52)
    print(f"{dataset_id} Validation RMSE (unseen units): {val_rmse:.2f} cycles")
    print(f"{dataset_id} Test Set RMSE   ({len(test_last)} test units): {test_rmse:.2f} cycles")
    print(f"{dataset_id} Test Set R² Score:              {test_r2:.3f}")
    print("=" * 52)

    # Serialize production model artifact
    model_path = os.path.join(output_dir, f'rul_model_{dataset_id}.pkl')
    joblib.dump(
        {
            'model': rf_model,
            'features': feature_cols,
            'active_sensors': active_sensors,
            'safety_buffer': val_rmse,
            'dataset_id': dataset_id
        },
        model_path
    )

    # Generate operational fleet triage report
    test_last['Predicted_RUL'] = test_preds
    test_last['Safe_RUL_LowerBound'] = (test_last['Predicted_RUL'] - val_rmse).clip(lower=0)

    def assign_alert(row):
        if row['Predicted_RUL'] <= 25 or row['Safe_RUL_LowerBound'] <= 10:
            return 'RED - CRITICAL'
        elif row['Predicted_RUL'] <= 60:
            return 'YELLOW - SCHEDULE'
        return 'GREEN - HEALTHY'

    test_last['Alert_Status'] = test_last.apply(assign_alert, axis=1)
    dispatch = test_last[
        ['unit_id', 'time_cycles', 'Predicted_RUL', 'Safe_RUL_LowerBound', 'Alert_Status']
    ].sort_values(by='Predicted_RUL', ascending=True)

    dispatch_path = os.path.join(output_dir, f'fleet_dispatch_{dataset_id}.csv')
    dispatch.to_csv(dispatch_path, index=False)

    counts = dispatch['Alert_Status'].value_counts()
    print(f"\nFleet Triage ({dataset_id}): "
          f"{counts.get('RED - CRITICAL', 0)} RED | "
          f"{counts.get('YELLOW - SCHEDULE', 0)} YELLOW | "
          f"{counts.get('GREEN - HEALTHY', 0)} GREEN")

    generate_plots(dataset_id, output_dir, y_test_true, test_preds, test_rmse, rf_model, feature_cols, dispatch)
    print(f"\nModel artifact, dispatch CSV, and charts saved to '{output_dir}/'")


def generate_plots(dataset_id, output_dir, y_true, y_pred, rmse, model, feature_cols, dispatch):
    """Export 300-DPI evaluation, feature importance, and fleet triage charts."""
    sort_idx = np.argsort(y_true)
    n_units = len(y_true)

    fig, ax = plt.subplots(figsize=(10, 5.5), dpi=300)
    ax.plot(range(1, n_units + 1), y_true[sort_idx], label='Actual RUL (Ground Truth)', color='#1f77b4', linewidth=2.5)
    ax.scatter(range(1, n_units + 1), y_pred[sort_idx], label='Predicted RUL (Random Forest)', color='#ff7f0e', alpha=0.85, s=32, zorder=3)
    ax.fill_between(range(1, n_units + 1), y_true[sort_idx] - rmse, y_true[sort_idx] + rmse, color='#1f77b4', alpha=0.12, label=f'±1 RMSE Band (±{rmse:.1f} cycles)')
    ax.set_title(f'NASA C-MAPSS {dataset_id}: Predicted vs. Actual RUL ({n_units} Units)', fontsize=13, fontweight='bold', pad=12)
    ax.set_xlabel('Test Engine Index (Sorted by True RUL)', fontsize=11)
    ax.set_ylabel('Remaining Useful Life (Cycles)', fontsize=11)
    ax.set_ylim(-5, 138)
    ax.grid(True, linestyle='--', alpha=0.4)
    ax.legend(loc='upper left', frameon=True, fontsize=10)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f'{dataset_id}_actual_vs_predicted.png'), dpi=300)
    plt.close()

    importances = pd.Series(model.feature_importances_, index=feature_cols)
    top_15 = importances.nlargest(15).sort_values(ascending=True)
    fig, ax = plt.subplots(figsize=(9, 6), dpi=300)
    bars = ax.barh(top_15.index, top_15.values, color='#2b5c8f', height=0.7)
    ax.set_title(f'{dataset_id} Top 15 Degradation Indicators (Feature Importance)', fontsize=13, fontweight='bold', pad=12)
    ax.set_xlabel('Relative Importance (Variance Reduction)', fontsize=11)
    ax.grid(True, axis='x', linestyle='--', alpha=0.4)
    for bar in bars:
        width = bar.get_width()
        ax.text(width + 0.002, bar.get_y() + bar.get_height() / 2, f'{width:.3f}', va='center', fontsize=9)
    ax.set_xlim(0, top_15.max() * 1.15)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f'{dataset_id}_feature_importance.png'), dpi=300)
    plt.close()

    color_map = {'RED - CRITICAL': '#d62728', 'YELLOW - SCHEDULE': '#ffbf00', 'GREEN - HEALTHY': '#2ca02c'}
    fig, ax = plt.subplots(figsize=(10, 5.5), dpi=300)
    for status, color in color_map.items():
        subset = dispatch[dispatch['Alert_Status'] == status]
        ax.scatter(subset['unit_id'], subset['Predicted_RUL'], label=f"{status} ({len(subset)} units)", color=color, s=45, edgecolors='black', linewidth=0.4, alpha=0.9)
    ax.axhline(25, color='#d62728', linestyle='--', linewidth=1.3, label='Critical Threshold (25 cycles)')
    ax.axhline(60, color='#e69f00', linestyle='--', linewidth=1.3, label='Maintenance Planning Threshold (60 cycles)')
    ax.set_title(f'{dataset_id} Operational Fleet Triage: Live RUL Alert Status', fontsize=13, fontweight='bold', pad=12)
    ax.set_xlabel('Engine Unit ID', fontsize=11)
    ax.set_ylabel('Predicted Remaining Useful Life (Cycles)', fontsize=11)
    ax.set_ylim(-5, 138)
    ax.grid(True, linestyle='--', alpha=0.35)
    ax.legend(loc='upper right', frameon=True, fontsize=9.5, ncol=2)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f'{dataset_id}_fleet_triage.png'), dpi=300)
    plt.close()


def simulate_stream(dataset_id: str, unit_id: int, output_dir: str = "outputs"):
    """Replay raw sensor packets cycle-by-cycle against a serialized model artifact."""
    dataset_id = dataset_id.upper()
    model_path = os.path.join(output_dir, f'rul_model_{dataset_id}.pkl')
    artifact = joblib.load(model_path)
    model = artifact['model']
    feature_cols = artifact['features']
    active_sensors = artifact['active_sensors']
    safety_buffer = artifact['safety_buffer']

    _, test_df, _, _, _ = load_cmapss_data(dataset_id)
    engine_stream = test_df[test_df['unit_id'] == unit_id].reset_index(drop=True)

    if engine_stream.empty:
        print(f"Unit #{unit_id} not found in {dataset_id}.")
        return

    buffer_history = []
    print(f"=== LIVE TELEMETRY STREAM: {dataset_id} | UNIT #{unit_id} ===\n")

    for _, raw_packet in engine_stream.iterrows():
        buffer_history.append(raw_packet)
        window_df = pd.DataFrame(buffer_history).tail(10)

        clean_row = {col: raw_packet[col] for col in ['op_setting_1', 'op_setting_2'] + active_sensors}
        for s in active_sensors:
            roll_mean = window_df[s].mean()
            clean_row[f'{s}_roll_mean'] = roll_mean
            clean_row[f'{s}_roll_std'] = window_df[s].std() if len(window_df) > 1 else 0.0
            clean_row[f'{s}_delta'] = raw_packet[s] - roll_mean

        pred_rul = model.predict(pd.DataFrame([clean_row])[feature_cols])[0]
        safe_rul = max(0.0, pred_rul - safety_buffer)

        if pred_rul <= 25 or safe_rul <= 10:
            status = "🔴 RED - CRITICAL ALERT"
        elif pred_rul <= 60:
            status = "🟡 YELLOW - SCHEDULE MAINT"
        else:
            status = "🟢 GREEN - HEALTHY"

        cycle = int(raw_packet['time_cycles'])
        if cycle % 10 == 0 or pred_rul <= 60:
            print(f"Cycle {cycle:3d} | T50 (s_4): {raw_packet['s_4']:7.2f} | Pred RUL: {pred_rul:5.1f} | Safe RUL: {safe_rul:5.1f} | {status}")
            time.sleep(0.1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="NASA C-MAPSS Predictive Maintenance & RUL Pipeline")
    parser.add_argument("--dataset", type=str, default="ALL", help="Dataset subset ID: FD001, FD003, or ALL (merged)")
    parser.add_argument("--mode", type=str, choices=["train", "stream"], default="train", help="Execution mode: 'train' or 'stream'")
    parser.add_argument("--unit", type=int, default=81, help="Target unit_id for live telemetry stream mode")
    args = parser.parse_args()

    if args.mode == "train":
        train_and_evaluate(dataset_id=args.dataset)
    elif args.mode == "stream":
        simulate_stream(dataset_id=args.dataset, unit_id=args.unit)