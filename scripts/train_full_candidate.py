import os

os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import csv
import hashlib
import json
import random
import time
from pathlib import Path

import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight

try:
    import tf_keras as keras
except ImportError:
    keras = tf.keras

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "data" / "models" / "production"
DATASET_DIR = MODEL_DIR / "MP_Data"
CANDIDATES_DIR = ROOT / "data" / "models" / "candidates"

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

SEQUENCE_LENGTH = 30
FEATURE_COUNT = 258
TEST_SIZE = 0.20
RANDOM_STATE = 42
EPOCHS = 300
BATCH_SIZE = 16


def natural_key(path):
    return (0, int(path.name)) if path.name.isdigit() else (1, path.name.casefold())


def load_sequence(folder):
    files = sorted(folder.glob("*.npy"), key=lambda p: natural_key(p))

    if len(files) != SEQUENCE_LENGTH:
        raise ValueError(f"{folder}: expected 30 frames, found {len(files)}")

    frames = []
    for file in files:
        frame = np.asarray(np.load(file, allow_pickle=False), dtype=np.float32)
        if frame.shape != (FEATURE_COUNT,):
            raise ValueError(f"{file}: invalid shape {frame.shape}")
        if not np.isfinite(frame).all():
            raise ValueError(f"{file}: contains NaN or infinite values")
        frames.append(frame)

    return np.stack(frames)


def main():
    random.seed(RANDOM_STATE)
    np.random.seed(RANDOM_STATE)
    tf.random.set_seed(RANDOM_STATE)

    if not DATASET_DIR.is_dir():
        raise FileNotFoundError(f"Dataset not found: {DATASET_DIR}")

    # Verify that the existing production labels use the requested order.
    label_files = [
        MODEL_DIR / "labels_v1.2.0.json",
        MODEL_DIR / "labels_v1.1.0.json",
        MODEL_DIR / "labels.json",
    ]
    existing_label_file = next((p for p in label_files if p.exists()), None)

    if existing_label_file is None:
        raise FileNotFoundError("Could not find an existing production labels file.")

    existing_labels = json.loads(existing_label_file.read_text(encoding="utf-8"))
    if existing_labels != ACTIONS:
        raise ValueError(
            f"Label order mismatch in {existing_label_file.name}. "
            "Training stopped to prevent incorrect output mapping."
        )

    print("=" * 70)
    print("SIGNSPEAKPH - FULL 22-CLASS RETRAINING")
    print("=" * 70)
    print(f"Dataset: {DATASET_DIR}")
    print(f"Labels verified: {existing_label_file.name}")
    print("Production model will NOT be modified.")

    X_data = []
    y_data = []
    class_counts = {}
    seen = set()

    for label_index, action in enumerate(ACTIONS):
        class_dir = DATASET_DIR / action

        if not class_dir.is_dir():
            raise FileNotFoundError(f"Missing class folder: {class_dir}")

        sequence_dirs = sorted(
            [p for p in class_dir.iterdir() if p.is_dir()], key=natural_key
        )

        count = 0
        for sequence_dir in sequence_dirs:
            sequence = load_sequence(sequence_dir)

            # Protect against accidental duplicate recordings.
            digest = hashlib.sha256(sequence.tobytes()).hexdigest()
            if digest in seen:
                print(f"Duplicate skipped: {action}/{sequence_dir.name}")
                continue

            seen.add(digest)
            X_data.append(sequence)
            y_data.append(label_index)
            count += 1

        if count == 0:
            raise ValueError(f"No usable sequences found for {action}")

        class_counts[action] = count
        print(f"{action:18} {count:4} sequences")

    X = np.asarray(X_data, dtype=np.float32)
    y = np.asarray(y_data, dtype=np.int64)

    if X.shape[1:] != (SEQUENCE_LENGTH, FEATURE_COUNT):
        raise ValueError(f"Unexpected dataset shape: {X.shape}")

    if len(np.unique(y)) != len(ACTIONS):
        raise ValueError("Not all 22 classes are represented.")

    print("\nDataset shape:", X.shape)
    print("Total unique sequences:", len(X))

    # Stratified split keeps every class represented in both sets.
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )

    y_train_cat = keras.utils.to_categorical(y_train, num_classes=len(ACTIONS))
    y_val_cat = keras.utils.to_categorical(y_val, num_classes=len(ACTIONS))

    # Balance the contribution of classes without duplicating recordings.
    weights = compute_class_weight(
        class_weight="balanced", classes=np.unique(y_train), y=y_train
    )
    class_weights = {
        int(class_index): float(weight)
        for class_index, weight in zip(np.unique(y_train), weights)
    }

    print(f"\nTraining samples: {len(X_train)}")
    print(f"Validation samples: {len(X_val)}")
    print("Class weighting enabled.")

    # Original SignSpeakPH LSTM architecture.
    model = keras.Sequential(
        [
            keras.layers.Input(shape=(30, 258)),
            keras.layers.LSTM(64, return_sequences=True, activation="relu"),
            keras.layers.Dropout(0.3),
            keras.layers.LSTM(128, return_sequences=True, activation="relu"),
            keras.layers.Dropout(0.3),
            keras.layers.LSTM(64, return_sequences=False, activation="relu"),
            keras.layers.Dropout(0.3),
            keras.layers.Dense(64, activation="relu"),
            keras.layers.Dense(32, activation="relu"),
            keras.layers.Dense(len(ACTIONS), activation="softmax"),
        ]
    )

    model.compile(
        optimizer="Adam",
        loss="categorical_crossentropy",
        metrics=["categorical_accuracy"],
    )

    model.summary()

    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_categorical_accuracy",
            mode="max",
            patience=25,
            restore_best_weights=True,
            verbose=1,
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=8, min_lr=0.000001, verbose=1
        ),
    ]

    print("\nStarting training...")
    start_time = time.time()

    history = model.fit(
        X_train,
        y_train_cat,
        validation_data=(X_val, y_val_cat),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        class_weight=class_weights,
        callbacks=callbacks,
        shuffle=True,
        verbose=2,
    )

    elapsed = time.time() - start_time

    # Create a separate candidate directory.
    candidate_id = time.strftime("full_retrain_%Y%m%d_%H%M%S")
    candidate_dir = CANDIDATES_DIR / candidate_id
    candidate_dir.mkdir(parents=True, exist_ok=False)

    keras_path = candidate_dir / "action.keras"
    model.save(keras_path)

    predictions = model.predict(X_val, verbose=0)
    predicted_labels = np.argmax(predictions, axis=1)

    report = classification_report(
        y_val,
        predicted_labels,
        labels=list(range(len(ACTIONS))),
        target_names=ACTIONS,
        output_dict=True,
        zero_division=0,
    )

    accuracy = float(np.mean(predicted_labels == y_val))

    with (candidate_dir / "classification_report.json").open(
        "w", encoding="utf-8"
    ) as f:
        json.dump(report, f, indent=2)

    with (candidate_dir / "labels.json").open("w", encoding="utf-8") as f:
        json.dump(ACTIONS, f, indent=2)

    with (candidate_dir / "class_counts.json").open("w", encoding="utf-8") as f:
        json.dump(class_counts, f, indent=2)

    with (candidate_dir / "training_history.json").open("w", encoding="utf-8") as f:
        json.dump(
            {
                key: [float(v) for v in values]
                for key, values in history.history.items()
            },
            f,
            indent=2,
        )

    with (candidate_dir / "confusion_matrix.csv").open(
        "w", newline="", encoding="utf-8"
    ) as f:
        writer = csv.writer(f)
        writer.writerow(["Actual / Predicted"] + ACTIONS)
        matrix = confusion_matrix(
            y_val, predicted_labels, labels=list(range(len(ACTIONS)))
        )
        for label, row in zip(ACTIONS, matrix):
            writer.writerow([label] + row.tolist())

    manifest = {
        "candidate_id": candidate_id,
        "type": "full_retraining_from_scratch",
        "status": "trained_pending_evaluation",
        "architecture": "LSTM64-LSTM128-LSTM64-Dense64-Dense32-Dense22",
        "input_shape": [30, 258],
        "labels": ACTIONS,
        "dataset": str(DATASET_DIR),
        "total_sequences": int(len(X)),
        "training_sequences": int(len(X_train)),
        "validation_sequences": int(len(X_val)),
        "class_counts": class_counts,
        "epochs_completed": len(history.history["loss"]),
        "batch_size": BATCH_SIZE,
        "class_weighting": True,
        "validation_accuracy": accuracy,
        "training_seconds": round(elapsed, 2),
        "keras_path": str(keras_path),
    }

    with (candidate_dir / "manifest.json").open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print("\n" + "=" * 70)
    print("TRAINING COMPLETED")
    print("=" * 70)
    print(f"Candidate: {candidate_id}")
    print(f"Validation accuracy: {accuracy:.4%}")
    print(f"Epochs completed: {len(history.history['loss'])}")
    print(f"Training time: {elapsed / 60:.2f} minutes")
    print(f"Saved model: {keras_path}")
    print(f"Reports: {candidate_dir}")
    print("\nPER-CLASS VALIDATION RESULTS")
    print(
        classification_report(
            y_val,
            predicted_labels,
            labels=list(range(len(ACTIONS))),
            target_names=ACTIONS,
            digits=4,
            zero_division=0,
        )
    )
    print("Production model remains unchanged.")
    print("Candidate is NOT yet approved for production.")


if __name__ == "__main__":
    main()
