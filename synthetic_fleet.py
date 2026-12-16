import os
import time
import numpy as np
import pandas as pd


def generate_synthetic_cmapss_batch(
    num_engines: int = 25,
    output_dir: str = "incoming_data",
    seed: int | None = None
):
    """Synthesize realistic 26-column C-MAPSS turbofan telemetry with exponential degradation."""
    rng = np.random.default_rng(seed)
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs("outputs", exist_ok=True)

    rows = []
    ground_truth = []

    for unit_id in range(501, 501 + num_engines):
        total_life = int(rng.integers(145, 265))
        true_rul = int(rng.integers(5, 135))
        observed_cycles = max(25, total_life - true_rul)
        actual_remaining = total_life - observed_cycles

        ground_truth.append({
            'unit_id': unit_id,
            'observed_cycles': observed_cycles,
            'True_RUL': actual_remaining
        })

        # Randomly assign single-fault (HPC) or dual-fault (HPC + Fan) degradation mode
        dual_fault = bool(rng.integers(0, 2))
        wear_rate = rng.uniform(0.022, 0.032)

        for cycle in range(1, observed_cycles + 1):
            remaining = total_life - cycle
            deg = np.exp(-wear_rate * remaining)

            # Sea-level operational settings with minor sensor jitter
            op1 = rng.normal(0.0, 0.002)
            op2 = rng.normal(0.0, 0.0003)
            op3 = 100.0

            # 21 physical sensors calibrated to C-MAPSS baselines and wear trajectories
            s1 = 518.67
            s2 = 642.15 + 1.8 * deg + rng.normal(0, 0.25)
            s3 = 1585.0 + 18.0 * deg + rng.normal(0, 3.0)
            s4 = 1400.0 + 26.0 * deg + rng.normal(0, 3.5)
            s5 = 14.62
            s6 = 21.61 - (0.015 * deg if dual_fault else 0.0)
            s7 = 554.3 - 2.6 * deg + rng.normal(0, 0.4)
            s8 = 2388.05 + (0.28 if dual_fault else 0.14) * deg + rng.normal(0, 0.03)
            s9 = 9050.0 + 35.0 * deg + rng.normal(0, 4.5)
            s10 = 1.30
            s11 = 47.25 + 1.15 * deg + rng.normal(0, 0.12)
            s12 = 522.1 - 2.1 * deg + rng.normal(0, 0.35)
            s13 = 2388.05 + (0.26 if dual_fault else 0.13) * deg + rng.normal(0, 0.03)
            s14 = 8132.0 + 28.0 * deg + rng.normal(0, 4.0)
            s15 = 8.41 + 0.09 * deg + rng.normal(0, 0.015)
            s16 = 0.03
            s17 = int(round(392 + 5.5 * deg + rng.normal(0, 0.8)))
            s18 = 2388
            s19 = 100.00
            s20 = 38.95 - 0.55 * deg + rng.normal(0, 0.08)
            s21 = 23.37 - 0.33 * deg + rng.normal(0, 0.05)

            rows.append([
                unit_id, cycle, op1, op2, op3,
                s1, s2, s3, s4, s5, s6, s7, s8, s9, s10,
                s11, s12, s13, s14, s15, s16, s17, s18, s19, s20, s21
            ])

    timestamp = int(time.time())
    final_file = os.path.join(output_dir, f"synthetic_fleet_{timestamp}.txt")
    temp_file = final_file + ".tmp"
    truth_file = os.path.join("outputs", f"synthetic_ground_truth_{timestamp}.csv")

    # Write to .tmp first, then atomically rename to .txt to prevent partial-read race conditions
    df = pd.DataFrame(rows)
    df.to_csv(temp_file, sep=" ", header=False, index=False, float_format="%.4f")
    os.replace(temp_file, final_file)
    pd.DataFrame(ground_truth).to_csv(truth_file, index=False)

    print(f"[GENERATED] Created '{final_file}' ({num_engines} brand-new engines, {len(df)} sensor packets)")
    print(f"[TRUTH LOG] Saved ground-truth RULs to '{truth_file}'")


if __name__ == "__main__":
    generate_synthetic_cmapss_batch(num_engines=25)