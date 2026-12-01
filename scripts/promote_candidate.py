"""Safely promote a validated SignSpeakPH candidate to production.

Promotion is explicit, backed up, hash-verified, and reversible.
The active VERSION file is updated last.
"""

import argparse
import hashlib
import json
import re
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PRODUCTION = ROOT / "data" / "models" / "production"
CANDIDATES = ROOT / "data" / "models" / "candidates"
BACKUPS = PRODUCTION / "backups"
TRAINING_LOCK = ROOT / "data" / "corrections" / "training.lock"


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, data):
    path.write_text(
        json.dumps(data, indent=2) + "\n",
        encoding="utf-8",
    )


def verify_copy(source, destination):
    shutil.copy2(source, destination)
    if sha256(source) != sha256(destination):
        raise RuntimeError(f"SHA-256 verification failed: {destination}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--new-version", required=True)
    parser.add_argument(
        "--confirm",
        help="Must exactly match the candidate ID to authorize promotion.",
    )
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.candidate):
        raise ValueError("Invalid candidate ID.")

    if not re.fullmatch(r"v\d+\.\d+\.\d+", args.new_version):
        raise ValueError("Version must use the format vMAJOR.MINOR.PATCH.")

    candidate_dir = CANDIDATES / args.candidate
    manifest_path = candidate_dir / "manifest.json"

    if not candidate_dir.is_dir() or not manifest_path.is_file():
        raise FileNotFoundError(f"Candidate not found: {candidate_dir}")

    manifest = read_json(manifest_path)

    if manifest.get("candidate_id") != args.candidate:
        raise ValueError("Candidate ID does not match its manifest.")

    if manifest.get("status") != "validated":
        raise ValueError("Candidate is not marked as validated.")

    if manifest.get("production_modified") is not False:
        raise ValueError("Candidate manifest has an unexpected production state.")

    if TRAINING_LOCK.exists():
        raise RuntimeError(
            "Training lock exists. Stop and verify no training is running."
        )

    version_file = PRODUCTION / "VERSION"
    old_version = version_file.read_text(encoding="utf-8").strip()

    if manifest.get("production_version") != old_version:
        raise ValueError(
            "Candidate was trained against a different production version."
        )

    if args.new_version == old_version:
        raise ValueError("New version must differ from current production.")

    targets = [
        PRODUCTION / f"action_{args.new_version}.tflite",
        PRODUCTION / f"labels_{args.new_version}.json",
        PRODUCTION / f"config_{args.new_version}.json",
    ]
    if any(path.exists() for path in targets):
        raise FileExistsError(
            "One or more target version files already exist. " "No files were changed."
        )

    current_labels_path = PRODUCTION / f"labels_{old_version}.json"
    current_config_path = PRODUCTION / f"config_{old_version}.json"
    current_keras_path = PRODUCTION / "action.keras"

    labels = read_json(current_labels_path)
    read_json(current_config_path)

    if manifest.get("labels") != labels:
        raise ValueError("Candidate label order differs from production.")

    candidate_keras = candidate_dir / "action.keras"
    candidate_tflite = candidate_dir / "action.tflite"

    for path in (candidate_keras, candidate_tflite):
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(f"Candidate model missing or empty: {path}")

    for path in (candidate_keras, candidate_tflite):
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(f"Candidate model missing or empty: {path}")

    # Validate the candidate's recorded evaluation results.
    accuracy = manifest.get("candidate_tflite_accuracy")
    baseline = manifest.get("baseline_production_tflite_accuracy")
    validation_samples = manifest.get("validation_samples")
    failed_classes = manifest.get("failed_classes", [])

    if not isinstance(accuracy, (int, float)) or not 0 <= accuracy <= 1:
        raise ValueError("Candidate validation accuracy is missing or invalid.")

    if not isinstance(baseline, (int, float)) or not 0 <= baseline <= 1:
        raise ValueError("Baseline validation accuracy is missing or invalid.")

    if not isinstance(validation_samples, int) or validation_samples <= 0:
        raise ValueError("Candidate has no valid validation samples.")

    if failed_classes:
        raise ValueError(f"Candidate has failed classes: {failed_classes}")

    if manifest.get("per_class_validation") is None:
        raise ValueError("Per-class validation results are missing.")

    # Calculate current artifact hashes for copy-integrity verification.
    candidate_hashes = {
        "action.keras": sha256(candidate_keras),
        "action.tflite": sha256(candidate_tflite),
    }

    if args.confirm != args.candidate:
        print("Promotion NOT performed.")
        print(f"Candidate: {args.candidate}")
        print(f"Current production: {old_version}")
        print(f"Proposed version: {args.new_version}")
        print("Review the candidate, then rerun with:")
        print(f"  --confirm {args.candidate}")
        return 2

    # Preserve every file that this operation may replace or relies on
    # as the previous production model bundle.
    backup_files = [
        "VERSION",
        "action.keras",
        "action.h5",
        "action.tflite",
        f"action_{old_version}.tflite",
        f"labels_{old_version}.json",
        f"config_{old_version}.json",
        "labels.json",
        "config.json",
        "classification_report.json",
    ]

    timestamp = time.strftime("%Y%m%d_%H%M%S")
    backup_dir = BACKUPS / f"production_before_{args.new_version}_{timestamp}"
    backup_dir.mkdir(parents=True, exist_ok=False)

    backup_entries = {}
    created_version_files = []

    try:
        for name in backup_files:
            source = PRODUCTION / name
            if not source.is_file():
                continue

            destination = backup_dir / name
            verify_copy(source, destination)
            backup_entries[name] = {
                "sha256": sha256(destination),
                "size": destination.stat().st_size,
            }

        if "VERSION" not in backup_entries or "action.keras" not in backup_entries:
            raise RuntimeError("Required production files were not backed up.")

        backup_manifest = {
            "backup_type": "production_model_bundle",
            "created_local": timestamp,
            "previous_version": old_version,
            "proposed_version": args.new_version,
            "candidate_id": args.candidate,
            "candidate_hashes": candidate_hashes,
            "files": backup_entries,
        }
        write_json(backup_dir / "backup_manifest.json", backup_manifest)

        # Verify every backup file again before touching production.
        for name, details in backup_entries.items():
            backup_file = backup_dir / name
            if sha256(backup_file) != details["sha256"]:
                raise RuntimeError(f"Backup verification failed: {name}")

        # Stage new versioned files before publishing them.
        staged = [
            (candidate_tflite, targets[0]),
            (current_labels_path, targets[1]),
            (current_config_path, targets[2]),
            (candidate_keras, current_keras_path),
        ]

        for source, destination in staged:
            temporary = destination.with_name(destination.name + ".promotion_tmp")

            verify_copy(source, temporary)

            if sha256(source) != sha256(temporary):
                raise RuntimeError(f"Staged file verification failed: {destination}")

            temporary.replace(destination)

            if destination in targets:
                created_version_files.append(destination)

        # Verify published model files before switching the active version.
        for source, destination in (
            (candidate_tflite, targets[0]),
            (current_labels_path, targets[1]),
            (current_config_path, targets[2]),
            (candidate_keras, current_keras_path),
        ):
            if sha256(source) != sha256(destination):
                raise RuntimeError(f"Published file verification failed: {destination}")

        # VERSION is the application switch. Update it last.
        temporary_version = PRODUCTION / "VERSION.promotion_tmp"
        temporary_version.write_text(args.new_version + "\n", encoding="utf-8")
        temporary_version.replace(version_file)

        promotion_record = {
            "candidate_hashes": candidate_hashes,
            "status": "promoted",
            "candidate_id": args.candidate,
            "previous_version": old_version,
            "new_version": args.new_version,
            "backup_directory": str(backup_dir.relative_to(ROOT)),
            "candidate_tflite_sha256": sha256(targets[0]),
            "candidate_keras_sha256": sha256(current_keras_path),
            "validation_accuracy": manifest.get("candidate_tflite_accuracy"),
            "validation_samples": manifest.get("validation_samples"),
            "unvalidated_classes": [
                label
                for label, result in manifest.get("per_class_validation", {}).items()
                if result.get("validation_samples", 0) == 0
            ],
        }
        write_json(backup_dir / "promotion_manifest.json", promotion_record)

        print("\nPROMOTION SUCCESSFUL")
        print(f"Production version: {args.new_version}")
        print(f"Candidate: {args.candidate}")
        print(f"Backup: {backup_dir}")
        print("Previous production files remain in the backup.")

    except Exception as promotion_error:
        print("\nPROMOTION FAILED.")
        print(f"Reason: {promotion_error}")

        try:
            backup_manifest_path = backup_dir / "backup_manifest.json"

            if not backup_manifest_path.is_file():
                raise RuntimeError("Verified backup manifest is unavailable.")

            recovery_manifest = read_json(backup_manifest_path)
            recovery_files = recovery_manifest.get("files", {})

            if "VERSION" not in recovery_files or "action.keras" not in recovery_files:
                raise RuntimeError("Backup is missing required recovery files.")

            # Verify every backup file before restoring anything.
            for name, details in recovery_files.items():
                backup_file = backup_dir / name

                if not backup_file.is_file():
                    raise FileNotFoundError(f"Backup file missing: {name}")

                if sha256(backup_file) != details["sha256"]:
                    raise RuntimeError(f"Backup hash mismatch: {name}")

            # Restore all previous production files except VERSION.
            for name in recovery_files:
                if name == "VERSION":
                    continue

                source = backup_dir / name
                destination = PRODUCTION / name
                temporary = destination.with_name(destination.name + ".recovery_tmp")

                verify_copy(source, temporary)
                temporary.replace(destination)

            # Restore VERSION last so the application continues using
            # the previous model bundle.
            version_source = backup_dir / "VERSION"
            temporary_version = PRODUCTION / "VERSION.recovery_tmp"

            verify_copy(version_source, temporary_version)
            temporary_version.replace(version_file)

            # Remove only new versioned files created by this attempt.
            # Never remove a file unless its contents match the expected source.
            expected_sources = {
                targets[0]: candidate_tflite,
                targets[1]: current_labels_path,
                targets[2]: current_config_path,
            }

            for destination in created_version_files:
                source = expected_sources[destination]

                if destination.is_file() and sha256(destination) == sha256(source):
                    destination.unlink()
            # Verify the restored production files.
            for name, details in recovery_files.items():
                restored = PRODUCTION / name

                if not restored.is_file():
                    raise RuntimeError(f"Restored file missing: {name}")

                if sha256(restored) != details["sha256"]:
                    raise RuntimeError(f"Restored file hash mismatch: {name}")

            print("\nAUTOMATIC RECOVERY SUCCESSFUL.")
            print(f"Restored production version: {old_version}")
            print(f"Verified backup: {backup_dir}")
            print("The previous production model is active again.")

        except Exception as recovery_error:
            print("\nAUTOMATIC RECOVERY FAILED.")
            print(f"Recovery error: {recovery_error}")
            print(f"Preserve and inspect this backup: {backup_dir}")
            print("Do not start the application until production is inspected.")

        raise


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(1)
