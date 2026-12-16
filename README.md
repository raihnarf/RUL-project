# Automated Turbofan Predictive Maintenance & RUL Pipeline

An end-to-end, event-driven predictive maintenance pipeline built on the **NASA C-MAPSS Turbofan Engine Degradation Dataset** (`FD001` + `FD003`). The system ingests raw multi-sensor telemetry, extracts rolling degradation dynamics without data leakage, predicts Remaining Useful Life (RUL), and runs an automated hot-folder watcher (`auto_watcher.py`) that triages incoming fleet logs into maintenance work orders.

## Performance Summary (200 Unseen Test Engines)
* **Validation RMSE:** 17.98 cycles
* **Test Set RMSE:** 18.68 cycles ($R^2 = 0.778$)
* **Fleet Triage:** 32 RED (Critical) | 29 YELLOW (Schedule) | 139 GREEN (Healthy)

## Diagnostics
![Actual vs Predicted RUL](outputs/ALL_actual_vs_predicted.png)
![Feature Importance](outputs/ALL_feature_importance.png)
![Fleet Triage](outputs/ALL_fleet_triage.png)

## Quick Start
1. Install dependencies: `pip install -r requirements.txt`
2. Train unified model: `python main.py --dataset ALL --mode train`
3. Start automated watcher: `python auto_watcher.py`
4. Generate unseen synthetic fleet batch: `python synthetic_fleet.py`


