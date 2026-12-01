"""
SignSpeakPH: compile all datasets, fine-tune, evaluate, and auto-deploy.

Run from the repository root:
    python scripts/retrain_and_deploy.py

Optional inventory-only check:
    python scripts/retrain_and_deploy.py --dry-run

Expected datasets:
1) Legacy production data:
   data/models/production/MP_Data/<label>/<sequence>/<frame>.npy

2) New recordings:
   data/models/retraining/MP_Data/<signer>/<session>/<label>/<sequence>/<frame>.npy

Approved correction sequences are also included as training-only examples when
they contain a valid (30, 258) landmark sequence.

Safety:
- Does not modify or delete any original MP_Data files.
- Trains from the current production Keras checkpoint.
- Evaluates the candidate against the currently active TFLite model.
- Deploys automatically only when overall and per-class regression checks pass.
- Writes versioned model/label/config files, then updates VERSION last.
- The Flask process must be restarted to load the newly deployed model.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import time
import uuid
from pathlib import Path

import numpy as np
import tensorflow as tf

ROOT = Path(__file__).resolve().parents[1]
PRODUCTION_DIR = ROOT / "data" / "models" / "production"
LEGACY_DATA_DIR = PRODUCTION_DIR / "MP_Data"
NEW_DATA_DIR = ROOT / "data" / "models" / "retraining" / "MP_Data"
APPROVED_CORRECTIONS_DIR = ROOT / "data" / "corrections" / "approved"
CANDIDATES_DIR = ROOT / "data" / "models" / "retraining" / "candidates"
VERSION_FILE = PRODUCTION_DIR / "VERSION"

SEQUENCE_LENGTH = 30
NUM_FEATURES = 258
VALIDATION_FRACTION = 0.20
EPOCHS = 15
BATCH_SIZE = 16
LEARNING_RATE = 0.0001
MAX_OVERALL_ACCURACY_DROP = 0.01
MIN_SEQUENCES_PER_CLASS = 10
RANDOM_SEED = 20261130


def read_json(path: Path):
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def write_json_atomic(path: Path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    temporary.replace(path)


def natural_key(path: Path):
    return (0, int(path.name)) if path.name.isdigit() else (1, path.name.casefold())


def load_sequence(sequence_dir: Path) -> np.ndarray:
    frame_files = sorted(sequence_dir.glob("*.npy"), key=natural_key)
    if len(frame_files) != SEQUENCE_LENGTH:
        raise ValueError(
            f"{sequence_dir}: expected {SEQUENCE_LENGTH} .npy frames; "
            f"found {len(frame_files)}"
        )

    frames = [
        np.asarray(np.load(frame, allow_pickle=False), dtype=np.float32)
        for frame in frame_files
    ]
    sequence = np.stack(frames)
    if sequence.shape != (SEQUENCE_LENGTH, NUM_FEATURES):
        raise ValueError(
            f"{sequence_dir}: expected {(SEQUENCE_LENGTH, NUM_FEATURES)}, "
            f"got {sequence.shape}"
        )
    if not np.isfinite(sequence).all():
        raise ValueError(f"{sequence_dir}: contains NaN or infinite values")
    return sequence


def sequence_dirs(class_dir: Path):
    return sorted(
        [path for path in class_dir.iterdir() if path.is_dir()],
        key=natural_key,
    )


def load_legacy_data(labels):
    """Load <MP_Data>/<label>/<sequence>/<frame>.npy."""
    result = {label: [] for label in labels}
    ignored = []

    if not LEGACY_DATA_DIR.is_dir():
        raise FileNotFoundError(
            f"Legacy production dataset not found: {LEGACY_DATA_DIR}"
        )

    known = set(labels)
    for class_dir in sorted(
        [path for path in LEGACY_DATA_DIR.iterdir() if path.is_dir()],
        key=natural_key,
    ):
        if class_dir.name not in known:
            ignored.append(class_dir.name)
            continue
        for seq_dir in sequence_dirs(class_dir):
            result[class_dir.name].append(load_sequence(seq_dir))

    return result, ignored


def load_new_data(labels):
    """Load <MP_Data>/<signer>/<session>/<label>/<sequence>/<frame>.npy."""
    result = {label: [] for label in labels}
    ignored = []
    if not NEW_DATA_DIR.is_dir():
        return result, ignored

    known = set(labels)
    for signer_dir in sorted(
        [path for path in NEW_DATA_DIR.iterdir() if path.is_dir()],
        key=natural_key,
    ):
        for session_dir in sorted(
            [path for path in signer_dir.iterdir() if path.is_dir()],
            key=natural_key,
        ):
            for class_dir in sorted(
                [path for path in session_dir.iterdir() if path.is_dir()],
                key=natural_key,
            ):
                if class_dir.name not in known:
                    ignored.append(class_dir.name)
                    continue
                for seq_dir in sequence_dirs(class_dir):
                    result[class_dir.name].append(load_sequence(seq_dir))

    return result, sorted(set(ignored))


def load_approved_corrections(labels):
    """Approved, consented corrections are training-only examples."""
    label_set = set(labels)
    result = {label: [] for label in labels}
    if not APPROVED_CORRECTIONS_DIR.is_dir():
        return result

    for path in sorted(APPROVED_CORRECTIONS_DIR.glob("*.json")):
        item = read_json(path)
        if item.get("status") != "approved":
            continue
        if item.get("training_status") == "trained_candidate":
            continue
        if item.get("sequence_included") is not True or "sequence" not in item:
            continue

        label = item.get("corrected_label")
        if label not in label_set:
            raise ValueError(
                f"{path.name}: corrected label {label!r} is not in active labels"
            )
        sequence = np.asarray(item["sequence"], dtype=np.float32)
        if sequence.shape != (SEQUENCE_LENGTH, NUM_FEATURES):
            raise ValueError(
                f"{path.name}: expected {(SEQUENCE_LENGTH, NUM_FEATURES)}, "
                f"got {sequence.shape}"
            )
        if not np.isfinite(sequence).all():
            raise ValueError(f"{path.name}: correction contains non-finite values")
        result[label].append(sequence)

    return result


def prepare_dataset(labels, legacy, new, corrections):
    """Keep legacy data in training; hold out new recordings for evaluation.

    If a class has fewer than two new sequences, reserve part of its legacy
    data for evaluation. Legacy samples have no signer/session metadata, so
    that fallback is explicitly marked as a non-independent holdout.
    """
    rng = np.random.default_rng(RANDOM_SEED)
    train_x, train_y, val_x, val_y = [], [], [], []
    counts = {}
    validation_sources = {}

    for class_index, label in enumerate(labels):
        old_samples = list(legacy[label])
        new_samples = list(new[label])
        correction_samples = list(corrections[label])

        if len(old_samples) + len(new_samples) < MIN_SEQUENCES_PER_CLASS:
            raise ValueError(
                f"{label}: only {len(old_samples) + len(new_samples)} dataset "
                f"sequences; at least {MIN_SEQUENCES_PER_CLASS} are required"
            )

        if len(new_samples) >= 2:
            indices = rng.permutation(len(new_samples))
            val_count = max(1, int(round(len(new_samples) * VALIDATION_FRACTION)))
            val_indices = set(indices[:val_count].tolist())
            for index, sample in enumerate(new_samples):
                if index in val_indices:
                    val_x.append(sample)
                    val_y.append(class_index)
                else:
                    train_x.append(sample)
                    train_y.append(class_index)
            train_x.extend(old_samples)
            train_y.extend([class_index] * len(old_samples))
            validation_sources[label] = "new recordings"
        else:
            if len(old_samples) < 2:
                raise ValueError(
                    f"{label}: need at least 2 new or legacy sequences for "
                    "a train/validation split"
                )
            indices = rng.permutation(len(old_samples))
            val_count = max(1, int(round(len(old_samples) * VALIDATION_FRACTION)))
            val_indices = set(indices[:val_count].tolist())
            for index, sample in enumerate(old_samples):
                if index in val_indices:
                    val_x.append(sample)
                    val_y.append(class_index)
                else:
                    train_x.append(sample)
                    train_y.append(class_index)
            train_x.extend(new_samples)
            train_y.extend([class_index] * len(new_samples))
            validation_sources[
                label
            ] = "legacy recordings (signer/session metadata unavailable)"

        # Approved corrections are always training-only and never validation.
        train_x.extend(correction_samples)
        train_y.extend([class_index] * len(correction_samples))

        counts[label] = {
            "legacy": len(old_samples),
            "new": len(new_samples),
            "approved_corrections": len(correction_samples),
            "training_total": (
                len(old_samples)
                + len(new_samples)
                - sum(1 for _ in [])
                + len(correction_samples)
            ),
            "validation_source": validation_sources[label],
        }

    x_train = np.asarray(train_x, dtype=np.float32)
    y_train = np.asarray(train_y, dtype=np.int64)
    x_val = np.asarray(val_x, dtype=np.float32)
    y_val = np.asarray(val_y, dtype=np.int64)

    if x_train.ndim != 3 or x_train.shape[1:] != (SEQUENCE_LENGTH, NUM_FEATURES):
        raise ValueError(f"Training tensor has unexpected shape: {x_train.shape}")
    if x_val.ndim != 3 or x_val.shape[1:] != (SEQUENCE_LENGTH, NUM_FEATURES):
        raise ValueError(f"Validation tensor has unexpected shape: {x_val.shape}")

    return x_train, y_train, x_val, y_val, counts


def get_tflite_predictions(model_path: Path, x, expected_classes):
    interpreter = tf.lite.Interpreter(model_path=str(model_path), num_threads=2)
    interpreter.allocate_tensors()
    input_detail = interpreter.get_input_details()[0]
    output_detail = interpreter.get_output_details()[0]

    if tuple(input_detail["shape"][-2:]) != (SEQUENCE_LENGTH, NUM_FEATURES):
        raise ValueError(f"TFLite input shape mismatch: {input_detail['shape']}")
    if input_detail["dtype"] != np.float32:
        raise TypeError(f"Expected float32 TFLite input, got {input_detail['dtype']}")
    if int(output_detail["shape"][-1]) != expected_classes:
        raise ValueError(
            f"Expected {expected_classes} output classes, "
            f"got {output_detail['shape'][-1]}"
        )

    predictions = []
    for sample in x:
        interpreter.set_tensor(
            input_detail["index"], sample[np.newaxis, ...].astype(np.float32)
        )
        interpreter.invoke()
        output = interpreter.get_tensor(output_detail["index"])[0]
        predictions.append(int(np.argmax(output)))
    return np.asarray(predictions, dtype=np.int64)


def make_tflite(model, destination: Path):
    signature = [tf.TensorSpec([1, SEQUENCE_LENGTH, NUM_FEATURES], tf.float32)]
    concrete = tf.function(
        lambda tensor: model(tensor, training=False),
        input_signature=signature,
    ).get_concrete_function()
    converter = tf.lite.TFLiteConverter.from_concrete_functions([concrete], model)
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS]
    converter.experimental_enable_resource_variables = True
    destination.write_bytes(converter.convert())


def accuracy(predictions, targets):
    return float(np.mean(predictions == targets))


def compare_classes(labels, y_true, baseline, candidate):
    report = {}
    failures = []
    for index, label in enumerate(labels):
        mask = y_true == index
        count = int(mask.sum())
        base_errors = int(np.sum(baseline[mask] != y_true[mask]))
        candidate_errors = int(np.sum(candidate[mask] != y_true[mask]))
        allowed = base_errors + 1
        passed = candidate_errors <= allowed
        report[label] = {
            "validation_samples": count,
            "baseline_errors": base_errors,
            "candidate_errors": candidate_errors,
            "maximum_allowed_errors": allowed,
            "passed": passed,
        }
        if not passed:
            failures.append(label)
    return report, failures


def next_version(current):
    match = re.fullmatch(r"v(\d+)\.(\d+)\.(\d+)", current.strip())
    if not match:
        raise ValueError(
            f"VERSION must use vMAJOR.MINOR.PATCH format; found {current!r}"
        )
    major, minor, patch = map(int, match.groups())
    return f"v{major}.{minor}.{patch + 1}"


def current_model_paths(labels_path, version):
    versioned = PRODUCTION_DIR / f"action_{version}.keras"
    fallback = PRODUCTION_DIR / "action.keras"
    keras_path = versioned if versioned.exists() else fallback
    tflite_path = PRODUCTION_DIR / f"action_{version}.tflite"
    if not keras_path.exists():
        raise FileNotFoundError(
            f"Current Keras checkpoint not found. Checked {versioned} and {fallback}"
        )
    if not tflite_path.exists():
        raise FileNotFoundError(f"Active TFLite model not found: {tflite_path}")
    return keras_path, tflite_path


def inventory(labels, legacy, new, corrections, ignored_legacy, ignored_new):
    print("\nDATASET INVENTORY")
    print(f"{'SIGN':<20} {'OLD':>7} {'NEW':>7} {'CORRECTIONS':>12} {'TOTAL':>8}")
    print("-" * 60)
    for label in labels:
        old_n = len(legacy[label])
        new_n = len(new[label])
        correction_n = len(corrections[label])
        print(
            f"{label:<20} {old_n:>7} {new_n:>7} {correction_n:>12} "
            f"{old_n + new_n + correction_n:>8}"
        )
    if ignored_legacy:
        print(
            "\nIgnored legacy folders not in active labels:", ", ".join(ignored_legacy)
        )
    if ignored_new:
        print("Ignored new-data folders not in active labels:", ", ".join(ignored_new))


def run(dry_run=False):
    if not VERSION_FILE.exists():
        raise FileNotFoundError(f"Missing production VERSION file: {VERSION_FILE}")
    current_version = VERSION_FILE.read_text(encoding="utf-8").strip()
    labels_path = PRODUCTION_DIR / f"labels_{current_version}.json"
    config_path = PRODUCTION_DIR / f"config_{current_version}.json"
    if not labels_path.exists() or not config_path.exists():
        raise FileNotFoundError(
            f"Missing labels/config files for active version {current_version}"
        )

    labels = read_json(labels_path)
    config = read_json(config_path)
    if len(labels) != 22 or len(set(labels)) != 22:
        raise ValueError(f"Expected 22 unique active labels; found {len(labels)}")
    if config.get("sequence_length", SEQUENCE_LENGTH) != SEQUENCE_LENGTH:
        raise ValueError("Active config sequence_length is not 30")
    if config.get("num_features", NUM_FEATURES) != NUM_FEATURES:
        raise ValueError("Active config num_features is not 258")

    keras_path, active_tflite = current_model_paths(labels_path, current_version)
    model = tf.keras.models.load_model(keras_path, compile=False)
    if tuple(model.input_shape) != (None, SEQUENCE_LENGTH, NUM_FEATURES):
        raise ValueError(f"Keras input shape mismatch: {model.input_shape}")
    if tuple(model.output_shape) != (None, len(labels)):
        raise ValueError(f"Keras output shape mismatch: {model.output_shape}")

    legacy, ignored_legacy = load_legacy_data(labels)
    new, ignored_new = load_new_data(labels)
    corrections = load_approved_corrections(labels)
    inventory(labels, legacy, new, corrections, ignored_legacy, ignored_new)

    x_train, y_train, x_val, y_val, counts = prepare_dataset(
        labels, legacy, new, corrections
    )
    print(f"\nTraining sequences: {len(x_train)}")
    print(f"Validation sequences: {len(x_val)}")
    print(f"Starting checkpoint: {keras_path.relative_to(ROOT)}")
    print(f"Active production version: {current_version}")

    if dry_run:
        print("\nDRY RUN: data loaded and validated; no model was trained or deployed.")
        return

    baseline_predictions = get_tflite_predictions(active_tflite, x_val, len(labels))
    baseline_accuracy = accuracy(baseline_predictions, y_val)

    # Recompile explicitly with integer class targets; preserve loaded weights.
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=3, restore_best_weights=True
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=2, min_lr=1e-6
        ),
    ]

    print("\nStarting combined-dataset fine-tuning...")
    model.fit(
        x_train,
        y_train,
        validation_data=(x_val, y_val),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        shuffle=True,
        callbacks=callbacks,
        verbose=2,
    )

    candidate_id = (
        time.strftime("candidate_%Y%m%d_%H%M%S", time.localtime())
        + "_"
        + uuid.uuid4().hex[:8]
    )
    candidate_dir = CANDIDATES_DIR / candidate_id
    candidate_dir.mkdir(parents=True, exist_ok=False)
    candidate_keras = candidate_dir / "action.keras"
    candidate_tflite = candidate_dir / "action.tflite"
    model.save(candidate_keras)
    make_tflite(model, candidate_tflite)

    candidate_predictions = get_tflite_predictions(candidate_tflite, x_val, len(labels))
    candidate_accuracy = accuracy(candidate_predictions, y_val)
    accuracy_drop = baseline_accuracy - candidate_accuracy
    per_class, failed_classes = compare_classes(
        labels, y_val, baseline_predictions, candidate_predictions
    )

    accepted = accuracy_drop <= MAX_OVERALL_ACCURACY_DROP and not failed_classes
    new_version = next_version(current_version)
    report = {
        "candidate_id": candidate_id,
        "status": "approved_for_deployment" if accepted else "rejected",
        "created_local": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime()),
        "previous_production_version": current_version,
        "proposed_production_version": new_version,
        "starting_keras_checkpoint": str(keras_path.relative_to(ROOT)),
        "labels": labels,
        "dataset_counts": counts,
        "training_sequences": int(len(x_train)),
        "validation_sequences": int(len(x_val)),
        "validation_split_policy": (
            "New recordings are held out where at least two exist per class. "
            "For classes without enough new recordings, a portion of legacy "
            "data is held out. Legacy data has no signer/session metadata, and "
            "the existing production model may already have seen those samples."
        ),
        "baseline_tflite_accuracy": baseline_accuracy,
        "candidate_tflite_accuracy": candidate_accuracy,
        "accuracy_drop": accuracy_drop,
        "maximum_allowed_accuracy_drop": MAX_OVERALL_ACCURACY_DROP,
        "per_class_validation": per_class,
        "failed_classes": failed_classes,
        "candidate_keras": str(candidate_keras.relative_to(ROOT)),
        "candidate_tflite": str(candidate_tflite.relative_to(ROOT)),
        "production_changed": False,
    }
    write_json_atomic(candidate_dir / "report.json", report)

    print(f"\nBaseline accuracy:  {baseline_accuracy:.4f}")
    print(f"Candidate accuracy: {candidate_accuracy:.4f}")
    print(f"Accuracy drop:      {accuracy_drop:.4f}")
    if failed_classes:
        print("Per-class regression failures:", ", ".join(failed_classes))

    if not accepted:
        print("\nCANDIDATE REJECTED. Production files were not changed.")
        print(f"Report: {candidate_dir / 'report.json'}")
        return

    # Write versioned artifacts first. Switch VERSION only after every artifact
    # is present, so app startup cannot select an incomplete version.
    new_tflite = PRODUCTION_DIR / f"action_{new_version}.tflite"
    new_keras = PRODUCTION_DIR / f"action_{new_version}.keras"
    new_labels = PRODUCTION_DIR / f"labels_{new_version}.json"
    new_config = PRODUCTION_DIR / f"config_{new_version}.json"

    shutil.copy2(candidate_tflite, new_tflite)
    shutil.copy2(candidate_keras, new_keras)
    write_json_atomic(new_labels, labels)
    write_json_atomic(new_config, config)

    # Verify deployed TFLite file before changing the active version pointer.
    deployed_predictions = get_tflite_predictions(new_tflite, x_val, len(labels))
    if not np.array_equal(deployed_predictions, candidate_predictions):
        for path in (new_tflite, new_keras, new_labels, new_config):
            path.unlink(missing_ok=True)
        raise RuntimeError("Deployed TFLite verification failed; VERSION unchanged.")

    temporary_version = VERSION_FILE.with_suffix(".tmp")
    temporary_version.write_text(new_version, encoding="utf-8")
    temporary_version.replace(VERSION_FILE)

    report["status"] = "deployed"
    report["production_changed"] = True
    report["deployed_version"] = new_version
    report["deployed_files"] = [
        str(path.relative_to(ROOT))
        for path in (new_tflite, new_keras, new_labels, new_config, VERSION_FILE)
    ]
    write_json_atomic(candidate_dir / "report.json", report)

    print(f"\nAUTO-APPROVED AND DEPLOYED: {new_version}")
    print("The previous version's files were retained for rollback.")
    print("Restart app.py so Flask loads the new TFLite model and labels.")
    print(f"Deployment report: {candidate_dir / 'report.json'}")


def main():
    parser = argparse.ArgumentParser(
        description="Compile SignSpeakPH datasets, retrain, evaluate, and auto-deploy."
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate and count datasets without training or deploying.",
    )
    args = parser.parse_args()
    run(dry_run=args.dry_run)


if __name__ == "__main__":
    main()
