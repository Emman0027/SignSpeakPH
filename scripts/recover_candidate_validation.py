"""Recover validation for a previously exported SignSpeakPH candidate.

This script evaluates an existing TFLite candidate without retraining.
It does not modify production models or correction records.
"""

import argparse
import hashlib
import os
import time

import train_correction_candidate as trainer

BASE_CHECKPOINT = (
    trainer.CANDIDATES_DIR / "candidate_20261126_022649_b1f6402c" / "action.keras"
)


def sha256_file(path):
    digest = hashlib.sha256()

    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def release_training_lock():
    try:
        owner_pid = int(trainer.LOCK_PATH.read_text(encoding="ascii").strip())
    except (OSError, ValueError):
        owner_pid = None

    if owner_pid == os.getpid():
        trainer.LOCK_PATH.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(
        description="Recover validation for an exported candidate."
    )
    parser.add_argument(
        "--candidate",
        required=True,
        help="Candidate folder name under data/models/candidates.",
    )
    args = parser.parse_args()

    if (
        not args.candidate
        or args.candidate in (".", "..")
        or "/" in args.candidate
        or "\\" in args.candidate
    ):
        raise ValueError("Invalid candidate folder name.")

    candidate_dir = trainer.CANDIDATES_DIR / args.candidate
    keras_path = candidate_dir / "action.keras"
    tflite_path = candidate_dir / "action.tflite"
    manifest_path = candidate_dir / "manifest.json"

    if not candidate_dir.is_dir():
        raise FileNotFoundError(candidate_dir)

    if not keras_path.is_file() or not tflite_path.is_file():
        raise FileNotFoundError("Candidate Keras or TFLite artifact is missing.")

    if manifest_path.exists():
        raise FileExistsError(
            f"Manifest already exists; refusing to overwrite: " f"{manifest_path}"
        )

    if not BASE_CHECKPOINT.is_file():
        raise FileNotFoundError(
            f"Expected base checkpoint is missing: {BASE_CHECKPOINT}"
        )

    # Prevent recovery from overlapping with another training operation.
    trainer.acquire_training_lock()

    try:
        labels = trainer.read_json(trainer.LABELS_PATH)
        version = trainer.VERSION_PATH.read_text(encoding="utf-8").strip()

        production_tflite = trainer.MODEL_DIR / f"action_{version}.tflite"

        if not production_tflite.is_file():
            raise FileNotFoundError(production_tflite)

        print("Loading deterministic replay dataset...")

        (
            replay_x,
            replay_y,
            validation_x,
            validation_y,
            class_counts,
        ) = trainer.load_replay_dataset(labels)

        print(f"Replay training samples: {len(replay_x)}")
        print(f"Validation samples: {len(validation_x)}")

        print("Evaluating production TFLite baseline...")

        baseline_predictions = trainer.get_tflite_predictions(
            production_tflite,
            validation_x,
            len(labels),
        )

        baseline_accuracy = trainer.accuracy(
            baseline_predictions,
            validation_y,
        )

        print("Evaluating saved candidate TFLite...")

        candidate_predictions = trainer.get_tflite_predictions(
            tflite_path,
            validation_x,
            len(labels),
        )

        candidate_accuracy = trainer.accuracy(
            candidate_predictions,
            validation_y,
        )

        accuracy_drop = baseline_accuracy - candidate_accuracy

        per_class_results, failed_classes = trainer.compare_per_class(
            labels,
            validation_y,
            baseline_predictions,
            candidate_predictions,
        )

        accepted = (
            accuracy_drop <= trainer.MAX_VALIDATION_ACCURACY_DROP and not failed_classes
        )

        manifest = {
            "training_mode": "replay_only",
            "recovered_validation": True,
            "candidate_id": args.candidate,
            "status": "validated" if accepted else "rejected",
            "created_utc": time.strftime(
                "%Y-%m-%dT%H:%M:%SZ",
                time.gmtime(),
            ),
            "base_checkpoint": str(BASE_CHECKPOINT.relative_to(trainer.ROOT)),
            "base_checkpoint_sha256": sha256_file(BASE_CHECKPOINT),
            "production_version": version,
            "labels": labels,
            "correction_ids": [],
            "replay_samples": len(replay_x),
            "correction_repeats": 0,
            "validation_samples": len(validation_x),
            "dataset_sequences_per_class": class_counts,
            "baseline_production_tflite_accuracy": baseline_accuracy,
            "candidate_tflite_accuracy": candidate_accuracy,
            "validation_accuracy_drop": accuracy_drop,
            "maximum_allowed_drop": (trainer.MAX_VALIDATION_ACCURACY_DROP),
            "per_class_validation": per_class_results,
            "failed_classes": failed_classes,
            "keras_path": str(keras_path.relative_to(trainer.ROOT)),
            "tflite_path": str(tflite_path.relative_to(trainer.ROOT)),
            "production_modified": False,
            "production_tflite_sha256": sha256_file(production_tflite),
            "candidate_tflite_sha256": sha256_file(tflite_path),
            "validation_recovery_note": (
                "Validation split regenerated using the deterministic "
                "dataset loader. This assumes the replay dataset has "
                "not changed since the original training run."
            ),
        }

        trainer.write_json(manifest_path, manifest)

        print(f"Baseline accuracy: {baseline_accuracy:.4f}")
        print(f"Candidate accuracy: {candidate_accuracy:.4f}")
        print(f"Accuracy drop: {accuracy_drop:.4f}")
        print("Allowed drop: " f"{trainer.MAX_VALIDATION_ACCURACY_DROP:.4f}")

        if failed_classes:
            print("Per-class regression: " + ", ".join(failed_classes))

        if not accepted:
            print("Candidate REJECTED. " "Latest candidate pointer remains unchanged.")
            print(f"Evaluation report: {manifest_path}")
            return

        pointer_path = trainer.CANDIDATES_DIR / "latest_candidate.json"

        trainer.write_json(
            pointer_path,
            {
                "candidate_id": args.candidate,
                "keras_path": str(keras_path.relative_to(trainer.ROOT)),
                "tflite_path": str(tflite_path.relative_to(trainer.ROOT)),
            },
        )

        print("Candidate PASSED validation and was staged.")
        print("Production Keras and TFLite files were NOT changed.")
        print(f"Evaluation report: {manifest_path}")

    finally:
        release_training_lock()


if __name__ == "__main__":
    main()
