
import argparse
import csv
from math import isfinite
from pathlib import Path


# Όρια κατασκευαστή και κωδικοποίηση τύπου προϊόντος
P1_WEAR_LIMIT_MIN = 240
P3_TORQUE_LIMIT_NM = 65
P3_RPM_LIMIT = 2800
TYPE_CODES = {"L": 0, "M": 1, "H": 2}

# Επιλέγουμε ρητά τις στήλες του σεναρίου. Πρόσθετα πεδία αγνοούνται.
BASE_COLUMNS = [
    "Type", "Rotational speed [rpm]", "Torque [Nm]", "Tool wear [min]",
    "Machine failure", "TWF", "PWF", "OSF",
    "P1_tool_hours", "P1_tool_hours_at_failure",
    "P3_rpm_torque_hours", "P3_rpm_torque_hours_at_failure",
]
NEW_COLUMNS = ["P1_wear_ratio", "P3_torque_ratio", "P3_rpm_ratio"]


def transform_row(source):
    #Krata metrites P1 P3
    row = {k: source[k] for k in BASE_COLUMNS if k != "Machine failure"}
    flags = [row[name].strip() for name in ("TWF", "PWF", "OSF")]
    if any(v not in ("0", "1") for v in flags):
        raise ValueError("Κάθε ένδειξη βλάβης πρέπει να είναι 0 ή 1.")
    row["Machine failure"] = int("1" in flags)
    product_type = row["Type"].strip().upper()
    if product_type not in TYPE_CODES:
        raise ValueError(f"Άγνωστη τιμή Type {product_type!r}")
    row["Type"] = TYPE_CODES[product_type]

    wear = float(row["Tool wear [min]"])
    torque = float(row["Torque [Nm]"])
    rpm = float(row["Rotational speed [rpm]"])
    if not all(isfinite(x) for x in (wear, torque, rpm)):
        raise ValueError("Μη έγκυρη μέτρηση αισθητήρα")

    row["P1_wear_ratio"] = f"{wear / P1_WEAR_LIMIT_MIN:.9f}"
    row["P3_torque_ratio"] = f"{torque / P3_TORQUE_LIMIT_NM:.9f}"
    row["P3_rpm_ratio"] = f"{rpm / P3_RPM_LIMIT:.9f}"
    return row


def preprocess(input_path):
    #Elenxos Eggrafwn
    input_path = Path(input_path).resolve()
    output_path = input_path.with_name("AI4I_P1_P3_processed.csv")
    if output_path.exists() and output_path.samefile(input_path):
        raise ValueError("Δώσε το αρχικό CSV ως είσοδο.")

    with input_path.open("r", encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        fields = reader.fieldnames or []
        if not fields or len(fields) != len(set(fields)):
            raise ValueError("Ελλιπείς ή διπλές επικεφαλίδες στο CSV.")
        if set(NEW_COLUMNS).intersection(fields):
            raise ValueError("Το αρχείο έχει ήδη υπολογισμένες στήλες.")
        missing = set(BASE_COLUMNS) - {"Machine failure"} - set(fields)
        if missing:
            raise ValueError(f"Λείπουν στήλες ({', '.join(sorted(missing))}).")
        columns = BASE_COLUMNS + NEW_COLUMNS
        rows = []
        for row in reader:
            if None in row or None in row.values():
                raise ValueError(f"Λάθος αριθμός πεδίων στη γραμμή {reader.line_num}.")
            try:
                rows.append(transform_row(row))
            except (KeyError, ValueError) as error:
                raise ValueError(f"Σφάλμα στη γραμμή {reader.line_num} ({error})") from error
        if not rows:
            raise ValueError("Το CSV δεν περιέχει εγγραφές.")

    with output_path.open("w", encoding="utf-8-sig", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Δημιουργήθηκε το {output_path} ({len(rows)} εγγραφές, {len(columns)} στήλες).")
    return output_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Προεπεξεργασία δεδομένων AI4I")
    parser.add_argument("input_csv", nargs="?", type=Path, help="Διαδρομή αρχικού CSV")
    args = parser.parse_args()
    source_path = args.input_csv
    if source_path is None:
        names = ("ai4i2020plus.csv", "ai4i2020plus(1).csv", "ai4i2020plus (1).csv")
        for name in names:
            source_path = Path(__file__).resolve().with_name(name)
            if source_path.is_file():
                break
    try:
        preprocess(source_path)
    except (OSError, ValueError, csv.Error) as error:
        parser.error(str(error))
