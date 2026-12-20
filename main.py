import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

from preprocess_ai4i import preprocess

ROOT = Path(__file__).resolve().parent
FEATURES = {
    "P1": ["Type", "P1_wear_ratio"],
    "P3": ["Type", "P3_rpm_torque_hours", "P3_torque_ratio", "P3_rpm_ratio", "P1_wear_ratio"],
}
AGE = {"P1": "P1_tool_hours", "P3": "P3_rpm_torque_hours"}


def hours_to_failure(minutes, failures):
    #Gia tis grammes prin apo kathe vlavi, vriskoume poses wres apomenoun
    hours = np.full(len(minutes), np.nan)
    end = np.full(len(minutes), -1)
    start = 0
    for i in np.flatnonzero(failures):
        hours[start:i] = (minutes[i] - minutes[start:i]) / 60
        end[start:i] = i
        start = i + 1  # kanoume skip ama h grammi exei vlavi
    return hours, end


def evaluate(part, model, X, y, end):
    #elenxos 20% se times pou exoun vlavi
    rows = np.arange(len(y))
    cutoff = int(0.80 * len(y))
    train = (end >= 0) & (end < cutoff)
    test = (rows >= cutoff) & (end >= 0)
    actual = y[test]
    predicted = np.full(len(actual), np.nan)
    mae = r2 = baseline_mae = np.nan

    if train.any() and test.any():
        model.fit(X.loc[train], y[train])
        predicted = model.predict(X.loc[test])
        mae = mean_absolute_error(actual, predicted)
        if np.ptp(actual) > 0:
            r2 = r2_score(actual, predicted)
        baseline_mae = np.mean(abs(actual - np.median(y[train])))

    score = {
        "model": part, "train_rows": train.sum(), "test_rows": test.sum(),
        "test_events": len(np.unique(end[test])), "mae_h": mae,
        "median_baseline_mae_h": baseline_mae, "r2": r2,
    }
    details = pd.DataFrame({
        "model": part, "row": rows[test] + 1, "actual_h": actual, "predicted_h": predicted
    })
    return score, details


def run(input_csv, output_dir):
    # 1. proepexergasia kai prosomoiosi xronou leitourgias
    processed = preprocess(input_csv)
    df = pd.read_csv(processed)
    # Οι κωδικοί 0, 1, 2 αντιστοιχούν σε 2, 3, 5 λεπτά ανά προϊόν.
    duration = np.array([2, 3, 5])[df["Type"].to_numpy(dtype=int)]
    wear = df["Tool wear [min]"].to_numpy()
    if not np.all((wear[1:] == 0) | (np.diff(wear) == duration[:-1])):
        raise ValueError("Έλεγξε τη χρονική σειρά των εγγραφών και τη φθορά εργαλείου.")
    minutes = duration.cumsum() - duration
    now = minutes[-1] / 60
    failures = {
        "P1": df["TWF"].to_numpy() == 1,
        "P3": (df["PWF"].to_numpy() == 1) | (df["OSF"].to_numpy() == 1),
    }
    targets = pd.DataFrame({"row": np.arange(1, len(df) + 1), "machine_h": minutes / 60})
    predictions, metrics, tests = [], [], []
    print(f"Προσομοιωμένες ώρες λειτουργίας μηχανής {now:.2f}")

    for part in ("P1", "P3"):
        # X = gnostes metriseis, y = wres mexri tin epomeni vlavi.
        X = df[FEATURES[part]]
        age = df[AGE[part]].to_numpy()
        failure = failures[part]
        y, end = hours_to_failure(minutes, failure)
        known = end >= 0
        targets[part + "_failure"] = failure.astype(int)
        targets[part + "_hours_to_failure"] = y

        # ekpaideusi. Split 80/20
        model = RandomForestRegressor(
            n_estimators=200, max_depth=8, min_samples_leaf=12, random_state=42, n_jobs=-1
        )
        score, test = evaluate(part, model, X, y, end)
        metrics.append(score)
        tests.append(test)

        remaining = np.nan
        if failure[-1]:
            print(f"{part} · Υπάρχει βλάβη στην τελευταία μέτρηση.")
        elif not np.isfinite(score["mae_h"]) or age[-1] > age[known].max():
            print(f"{part} · Ανεπαρκές ιστορικό για πρόβλεψη.")
        else:
            model.fit(X.loc[known], y[known])
            remaining = model.predict(X.tail(1))[0]
            print(f"{part} · Σε {remaining:.2f} ώρες, στην ώρα {now + remaining:.2f} της μηχανής.")
            print(f"   MAE μοντέλου {score['mae_h']:.2f} h, MAE διαμέσου {score['median_baseline_mae_h']:.2f} h.")

        predictions.append({
            "model": part, "events": failure.sum(), "machine_now_h": now,
            "part_age_h": age[-1], "remaining_h": remaining, "machine_hour_at_failure": now + remaining,
        })

    #save metrics to csv
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    tables = {
        "predictions": pd.DataFrame(predictions), "metrics": pd.DataFrame(metrics),
        "test_predictions": pd.concat(tests, ignore_index=True), "targets": targets,
    }
    for name, table in tables.items():
        table.to_csv(output_dir / f"{name}.csv", index=False, encoding="utf-8-sig", float_format="%.8f")
    return tables["predictions"], tables["metrics"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Πρόβλεψη βλαβών P1 και P3")
    parser.add_argument("input_csv", nargs="?", type=Path, default=ROOT / "ai4i2020plus.csv")
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    run(args.input_csv, args.out)
