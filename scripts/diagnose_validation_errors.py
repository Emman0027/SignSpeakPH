import os

os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import csv
import hashlib
from pathlib import Path

import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split

try:
    import tf_keras as keras
except ImportError:
    keras = tf.keras

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "data/models/production/MP_Data"
CANDIDATE = ROOT / "data/models/candidates/full_retrain_20261130_115924"
MODEL_PATH = CANDIDATE / "action.keras"

ACTIONS = [
    "kamusta",
    "salamat",
    "mahalkita",
    "oo",
    "hindi",
    "sino",
    "saan",
    "ulitin",
    "pakiusap",
    "paalam",
    "tulong",
    "walang_anuman",
    "malungkot",
    "gusto",
    "hindi_gusto",
    "tulog",
    "masaya",
    "takot",
    "patawad",
    "pera",
    "nanay",
    "tatay",
]


def natural_key(path):
    return (0, int(path.name)) if path.name.isdigit() else (1, path.name.casefold())


def load_sequence(folder):
    files = sorted(folder.glob("*.npy"), key=natural_key)
    if len(files) != 30:
        raise ValueError(f"{folder}: expected 30 frames, found {len(files)}")

    frames = []
    for file in files:
        frame = np.asarray(np.load(file, allow_pickle=False), dtype=np.float32)
        if frame.shape != (258,) or not np.isfinite(frame).all():
            raise ValueError(f"Invalid frame: {file}")
        frames.append(frame)

    return np.stack(frames)


def main():
    X, y, paths = [], [], []
    seen = set()

    print("Reconstructing original dataset...")

    for label_index, action in enumerate(ACTIONS):
        folders = sorted(
            [p for p in (DATASET / action).iterdir() if p.is_dir()], key=natural_key
        )

        for folder in folders:
            sequence = load_sequence(folder)
            digest = hashlib.sha256(sequence.tobytes()).hexdigest()

            if digest in seen:
                continue

            seen.add(digest)
            X.append(sequence)
            y.append(label_index)
            paths.append(str(folder))

    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y, dtype=np.int64)

    X_train, X_val, y_train, y_val, paths_train, paths_val = train_test_split(
        X, y, paths, test_size=0.20, random_state=42, stratify=y
    )

    print("Validation samples:", len(X_val))
    print("Loading candidate model...")

    model = keras.models.load_model(MODEL_PATH, compile=False)
    probabilities = model.predict(X_val, verbose=0)
    predictions = np.argmax(probabilities, axis=1)

    output_file = CANDIDATE / "validation_misclassified.csv"

    errors = []

    for i, (actual, predicted) in enumerate(zip(y_val, predictions)):
        if actual == predicted:
            continue

        confidence = float(probabilities[i][predicted])

        row = {
            "actual": ACTIONS[actual],
            "predicted": ACTIONS[predicted],
            "confidence": round(confidence, 4),
            "sequence_folder": paths_val[i],
        }
        errors.append(row)

    with output_file.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(
            f, fieldnames=["actual", "predicted", "confidence", "sequence_folder"]
        )
        writer.writeheader()
        writer.writerows(errors)

    print("\nMISCLASSIFIED MASAYA AND SAAN")
    for row in errors:
        if row["actual"] in ("masaya", "saan"):
            print(
                f'{row["actual"]:10} -> {row["predicted"]:15} '
                f'confidence={row["confidence"]:.4f} '
                f'folder={Path(row["sequence_folder"]).name}'
            )

    print("\nTOTAL VALIDATION ERRORS:", len(errors))
    print("Saved all errors to:", output_file)


if __name__ == "__main__":
    main()
