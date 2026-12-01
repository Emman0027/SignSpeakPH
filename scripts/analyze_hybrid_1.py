import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "data" / "models" / "production"
RESULT_DIR = ROOT / "data" / "models" / "hybrid_1"

CSV_PATH = RESULT_DIR / "hybrid_1_predictions.csv"
V1_LABELS_PATH = MODEL_DIR / "labels_v1.0.0.json"

with open(V1_LABELS_PATH, encoding="utf-8") as f:
    label_data = json.load(f)

if isinstance(label_data, list):
    v1_labels = set(label_data)
else:
    v1_labels = set(
        label_data.get("labels")
        or label_data.get("actions")
        or label_data.get("classes")
        or []
    )

model_columns = [
    "v1.0.0_prediction",
    "v1.1.0_prediction",
    "v1.2.0_prediction",
    "v1.3.0_prediction",
    "hybrid_1_prediction",
]

totals = Counter()
correct = defaultdict(Counter)
errors = Counter()
v1_supported_total = 0
v1_supported_correct = 0

with open(CSV_PATH, newline="", encoding="utf-8") as f:
    for row in csv.DictReader(f):
        actual = row["actual"]
        totals[actual] += 1

        for column in model_columns:
            prediction = row[column]

            if prediction == actual:
                correct[actual][column] += 1

        # Count errors from Hybrid 1 only.
        hybrid_prediction = row["hybrid_1_prediction"]

        if hybrid_prediction != actual:
            errors[(actual, hybrid_prediction)] += 1

        if actual in v1_labels:
            v1_supported_total += 1
            if row["v1.0.0_prediction"] == actual:
                v1_supported_correct += 1

print("\nHYBRID 1 PER-SIGN ACCURACY")
print("=" * 90)

headers = [
    "Sign",
    "Samples",
    "v1.0",
    "v1.1",
    "v1.2",
    "v1.3",
    "Hybrid 1",
]

print(
    f"{headers[0]:18} {headers[1]:>7} "
    f"{headers[2]:>8} {headers[3]:>8} "
    f"{headers[4]:>8} {headers[5]:>8} "
    f"{headers[6]:>10}"
)

for sign in sorted(totals):
    count = totals[sign]
    values = []

    for column in model_columns:
        if column == "v1.0.0_prediction" and sign not in v1_labels:
            values.append("N/A")
        else:
            accuracy = correct[sign][column] / count * 100
            values.append(f"{accuracy:.1f}%")

    print(
        f"{sign:18} {count:7} "
        f"{values[0]:>8} {values[1]:>8} "
        f"{values[2]:>8} {values[3]:>8} "
        f"{values[4]:>10}"
    )

print("\nV1.0.0 SPECIALIST PERFORMANCE")
print("=" * 50)
print(f"Supported labels: {', '.join(sorted(v1_labels))}")
print(f"Supported samples: {v1_supported_total}")

if v1_supported_total:
    accuracy = v1_supported_correct / v1_supported_total * 100
    print(
        f"Accuracy on supported signs: "
        f"{accuracy:.2f}% "
        f"({v1_supported_correct}/{v1_supported_total})"
    )

print("\nMOST COMMON HYBRID 1 ERRORS")
print("=" * 50)

for (actual, predicted), count in errors.most_common(15):
    print(f"Actual: {actual:18} Predicted: {predicted:18} Count: {count}")

print("\nAnalysis completed.")
