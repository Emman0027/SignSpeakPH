"""Restore a previous SignSpeakPH production model bundle from backup."""

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PRODUCTION = ROOT / "data" / "models" / "production"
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--backup",
        required=True,
        help="Backup directory name inside production/backups.",
    )
    parser.add_argument(
        "--confirm-rollback",
        help="Must exactly match the backup directory name.",
    )
    args = parser.parse_args()

    backup_dir = BACKUPS / args.backup

    if not backup_dir.is_dir():
        raise FileNotFoundError(f"Backup not found: {backup_dir}")

    # Do not allow paths outside the backup directory.
    if backup_dir.resolve().parent != BACKUPS.resolve():
        raise ValueError("Invalid backup directory.")

    manifest_path = backup_dir / "backup_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError("Backup manifest is missing.")

    manifest = read_json(manifest_path)

    if manifest.get("backup_type") != "production_model_bundle":
        raise ValueError("This is not a production model backup.")

    previous_version = manifest.get("previous_version")
    if not previous_version:
        raise ValueError("Backup does not contain a previous version.")

    files = manifest.get("files", {})
    if "VERSION" not in files or "action.keras" not in files:
        raise ValueError("Backup is missing required production files.")

    # Verify the complete backup before restoring anything.
    for name, details in files.items():
        if Path(name).name != name:
            raise ValueError(f"Invalid filename in backup manifest: {name}")

        source = backup_dir / name
        if not source.is_file():
            raise FileNotFoundError(f"Backup file is missing: {name}")

        if sha256(source) != details.get("sha256"):
            raise ValueError(f"Backup SHA-256 mismatch: {name}")

        if source.stat().st_size != details.get("size"):
            raise ValueError(f"Backup file size mismatch: {name}")

    if TRAINING_LOCK.exists():
        raise RuntimeError(
            "Training lock exists. Verify no training is running before rollback."
        )

    if args.confirm_rollback != args.backup:
        print("ROLLBACK NOT PERFORMED.")
        print(f"Backup: {args.backup}")
        print(f"Previous production version: {previous_version}")
        print("Verify the backup, then rerun with:")
        print(f"  --confirm-rollback {args.backup}")
        return 2

    # Restore all files except VERSION first.
    for name in files:
        if name == "VERSION":
            continue

        source = backup_dir / name
        destination = PRODUCTION / name
        temporary = destination.with_name(destination.name + ".rollback_tmp")

        shutil.copy2(source, temporary)

        if sha256(source) != sha256(temporary):
            temporary.unlink(missing_ok=True)
            raise RuntimeError(f"Restore verification failed: {name}")

        temporary.replace(destination)

    # Restore VERSION last, after all other files are verified.
    version_source = backup_dir / "VERSION"
    version_destination = PRODUCTION / "VERSION"
    temporary_version = PRODUCTION / "VERSION.rollback_tmp"

    shutil.copy2(version_source, temporary_version)

    if sha256(version_source) != sha256(temporary_version):
        temporary_version.unlink(missing_ok=True)
        raise RuntimeError("VERSION restore verification failed.")

    temporary_version.replace(version_destination)

    # Final verification of restored files.
    for name, details in files.items():
        restored = PRODUCTION / name
        if not restored.is_file() or sha256(restored) != details["sha256"]:
            raise RuntimeError(f"Final restore verification failed: {name}")

    print("\nROLLBACK SUCCESSFUL")
    print(f"Restored production version: {previous_version}")
    print(f"Restored files: {len(files)}")
    print(f"Backup retained: {backup_dir}")
    print("Newer versioned model files were retained.")


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(1)
