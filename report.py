import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

PARTS = {"P1": "Φθορά εργαλείου", "P3": "Στροφές και ροπή"}


def plot_results(folder):
    clock = pd.read_csv(folder / "targets.csv", index_col="row")["machine_h"]
    tests = pd.read_csv(folder / "test_predictions.csv")
    clock = clock.iloc[int(0.80 * len(clock)):]  # last 20%

    for part, title in PARTS.items():
        data = tests.loc[tests["model"] == part].set_index("row")
        data = data.reindex(clock.index)


        fig, ax = plt.subplots(figsize=(11, 5))
        ax.plot(clock, data["actual_h"], color="#007770", lw=2, label="Παρατηρημένος χρόνος")
        ax.plot(clock, data["predicted_h"], color="#C54E0B", lw=1, label="Πρόβλεψη Random Forest")
        ax.set_title(f"{part}  ·  {title}", loc="left", fontsize=16, weight="bold", pad=14)
        ax.set_xlabel("Συνολικές ώρες λειτουργίας μηχανής (προσομοίωση)", labelpad=10)
        ax.set_ylabel("Ώρες μέχρι την επόμενη βλάβη", labelpad=10)
        ax.set_ylim(bottom=0)
        ax.set_xlim(clock.iloc[0], clock.iloc[-1])
        ax.grid(axis="y", color="#DBE3E9")
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=6)
        ax.legend(loc="lower right", bbox_to_anchor=(1, 1.01), ncol=2, frameon=False)
        fig.tight_layout(pad=1.6)
        fig.savefig(folder / f"{part}.png", dpi=180)

    plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Δημιουργία γραφημάτων P1 και P3")
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "results")
    args = parser.parse_args()
    try:
        plot_results(args.out)
    except (OSError, KeyError, ValueError) as error:
        parser.error(f"{error} Έλεγξε τον φάκελο ή εκτέλεσε πρώτα python main.py.")
