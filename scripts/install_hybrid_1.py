"""
Install Hybrid 1 (v1.0.0-v1.3.0 ensemble) into the existing SignSpeakPH app.

This installer:
- validates the four historical TFLite and label files before changing app.py;
- creates a timestamped app.py backup;
- adds Hybrid 1 to the existing model registry and runtime;
- reuses the existing admin Settings model selector;
- never modifies or retrains the production model.

Run from the project root:
    python scripts/install_hybrid_1.py
"""

from __future__ import annotations

import json
import py_compile
import shutil
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
APP_PATH = ROOT / "app.py"

MEMBERS = [
    {
        "id": "v1.0.0",
        "model_path": "data/models/production/action_v1.0.0.tflite",
        "labels_path": "data/models/production/labels_v1.0.0.json",
    },
    {
        "id": "v1.1.0",
        "model_path": "data/models/production/action_v1.1.0.tflite",
        "labels_path": "data/models/production/labels_v1.1.0.json",
    },
    {
        "id": "v1.2.0",
        "model_path": "data/models/production/action_v1.2.0.tflite",
        "labels_path": "data/models/production/labels_v1.2.0.json",
    },
    {
        "id": "v1.3.0",
        "model_path": "data/models/production/action_v1.3.0.tflite",
        "labels_path": "data/models/production/labels_v1.3.0.json",
    },
]


def validate_assets() -> None:
    missing = []
    invalid = []

    for member in MEMBERS:
        model_path = ROOT / member["model_path"]
        labels_path = ROOT / member["labels_path"]

        if not model_path.is_file():
            missing.append(str(model_path.relative_to(ROOT)))

        if not labels_path.is_file():
            missing.append(str(labels_path.relative_to(ROOT)))
            continue

        try:
            data = json.loads(labels_path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                labels = (
                    data.get("actions") or data.get("labels") or data.get("classes")
                )
            else:
                labels = data
            if not isinstance(labels, list) or not labels:
                raise ValueError("labels must be a non-empty JSON list")
        except Exception as exc:
            invalid.append(f"{labels_path.relative_to(ROOT)}: {exc}")

    if missing or invalid:
        details = []
        if missing:
            details.append(
                "Missing required Hybrid 1 files:\n  - " + "\n  - ".join(missing)
            )
        if invalid:
            details.append("Invalid label files:\n  - " + "\n  - ".join(invalid))
        raise RuntimeError("\n".join(details))


def replace_once(source: str, old: str, new: str, description: str) -> str:
    count = source.count(old)
    if count != 1:
        raise RuntimeError(
            f"Expected exactly one insertion point for {description}; found {count}. "
            "No changes were made. Your app.py may differ from the version this "
            "installer targets."
        )
    return source.replace(old, new, 1)


def main() -> int:
    if not APP_PATH.is_file():
        print("ERROR: app.py was not found. Run this script from the project checkout.")
        return 1

    try:
        validate_assets()
        original = APP_PATH.read_text(encoding="utf-8")

        if '"hybrid_1"' in original and '"hybrid_voting"' in original:
            print("Hybrid 1 already appears to be installed. No changes made.")
            return 0

        updated = original

        # 1. Register Hybrid 1. Existing Settings UI reads this registry dynamically.
        registry_anchor = "    # Validated candidate\n"
        registry_entry = """    # Hybrid 1: equal voting across the four historical releases only.
    "hybrid_1": {
        "name": "Hybrid 1 — Historical Ensemble (Experimental)",
        "kind": "hybrid_voting",
        "members": [
            {
                "id": "v1.0.0",
                "model_path": "data/models/production/action_v1.0.0.tflite",
                "labels_path": "data/models/production/labels_v1.0.0.json",
            },
            {
                "id": "v1.1.0",
                "model_path": "data/models/production/action_v1.1.0.tflite",
                "labels_path": "data/models/production/labels_v1.1.0.json",
            },
            {
                "id": "v1.2.0",
                "model_path": "data/models/production/action_v1.2.0.tflite",
                "labels_path": "data/models/production/labels_v1.2.0.json",
            },
            {
                "id": "v1.3.0",
                "model_path": "data/models/production/action_v1.3.0.tflite",
                "labels_path": "data/models/production/labels_v1.3.0.json",
            },
        ],
        "tie_breaker": "v1.3.0",
        "status": "experimental",
        "warning": (
            "Experimental four-model ensemble. Evaluated on MP_Data, which may "
            "overlap with historical training data. Test live before relying on it."
        ),
    },
"""
        updated = replace_once(
            updated,
            registry_anchor,
            registry_entry + registry_anchor,
            "model registry",
        )

        # 2. Load four isolated TFLite interpreters as one cached ensemble runtime.
        runtime_anchor = """        info = MODEL_REGISTRY[model_id]

        model_path = _model_file_path(info["model_path"])
"""
        runtime_code = """        info = MODEL_REGISTRY[model_id]

        if info["kind"] == "hybrid_voting":
            members = []
            all_labels = []

            for member_info in info["members"]:
                member_model_path = _model_file_path(member_info["model_path"])
                if not os.path.isfile(member_model_path):
                    raise FileNotFoundError(
                        f"Hybrid member model not found: {member_model_path}"
                    )

                member_labels = _read_model_labels(member_info["labels_path"])
                member_interpreter = tflite.Interpreter(
                    model_path=member_model_path,
                    num_threads=2,
                )
                member_interpreter.allocate_tensors()
                member_inputs = member_interpreter.get_input_details()
                member_outputs = member_interpreter.get_output_details()

                if len(member_inputs) != 1 or len(member_outputs) != 1:
                    raise ValueError(
                        f"Hybrid member {member_info['id']} must have one input and one output."
                    )
                if tuple(member_inputs[0]["shape"]) != (1, 30, 258):
                    raise ValueError(
                        f"Hybrid member {member_info['id']} has an incompatible input shape."
                    )
                if int(member_outputs[0]["shape"][-1]) != len(member_labels):
                    raise ValueError(
                        f"Hybrid member {member_info['id']} output size does not match its labels."
                    )
                if member_inputs[0]["dtype"] != np.float32:
                    raise ValueError(
                        f"Hybrid member {member_info['id']} does not accept float32 input."
                    )

                members.append(
                    {
                        "id": member_info["id"],
                        "interpreter": member_interpreter,
                        "input_details": member_inputs,
                        "output_details": member_outputs,
                        "labels": member_labels,
                        "lock": threading.Lock(),
                    }
                )
                for label in member_labels:
                    if label not in all_labels:
                        all_labels.append(label)

            if len(members) != 4:
                raise ValueError("Hybrid 1 must contain exactly four historical models.")

            runtime = {
                "kind": "hybrid_voting",
                "members": members,
                "labels": all_labels,
                "threshold": 0.70,
                "tie_breaker": info.get("tie_breaker", "v1.3.0"),
            }
            MODEL_RUNTIME_CACHE[model_id] = runtime
            logger.info("Hybrid 1 runtime loaded with %d historical models.", len(members))
            return runtime

        model_path = _model_file_path(info["model_path"])
"""
        updated = replace_once(
            updated,
            runtime_anchor,
            runtime_code,
            "runtime loader",
        )

        # 3. Add Hybrid 1 to the existing Settings availability check.
        availability_anchor = """            if model_id != "production":
                model_path = _model_file_path(info["model_path"])

                available = os.path.isfile(model_path)

                if info["kind"] == "tflite_manifest":
"""
        availability_code = """            if model_id != "production":
                if info["kind"] == "hybrid_voting":
                    available = all(
                        os.path.isfile(_model_file_path(member["model_path"]))
                        and os.path.isfile(_model_file_path(member["labels_path"]))
                        for member in info["members"]
                    )
                else:
                    model_path = _model_file_path(info["model_path"])
                    available = os.path.isfile(model_path)

                if info["kind"] == "tflite_manifest":
"""
        updated = replace_once(
            updated,
            availability_anchor,
            availability_code,
            "Settings model availability",
        )

        # 4. Run each member on the same landmark sequence and produce vote scores.
        inference_anchor = """    else:
        return jsonify({"error": "Unsupported model runtime."}), 500
"""
        inference_code = """    elif runtime["kind"] == "hybrid_voting":
        vote_counts = {label: 0 for label in runtime["labels"]}
        member_predictions = {}

        for member in runtime["members"]:
            with member["lock"]:
                member_interpreter = member["interpreter"]
                member_interpreter.set_tensor(
                    member["input_details"][0]["index"],
                    input_data,
                )
                member_interpreter.invoke()
                member_scores = member_interpreter.get_tensor(
                    member["output_details"][0]["index"]
                )[0]

            member_scores = np.nan_to_num(
                np.asarray(member_scores, dtype=np.float32),
                nan=-np.inf,
                posinf=-np.inf,
                neginf=-np.inf,
            )
            if not np.isfinite(member_scores).any():
                continue

            member_index = int(np.argmax(member_scores))
            member_label = member["labels"][member_index]
            member_predictions[member["id"]] = member_label
            vote_counts[member_label] = vote_counts.get(member_label, 0) + 1

        if not member_predictions:
            return jsonify({
                "text": "",
                "confidence": 0.0,
                "message": "Hybrid 1 could not produce a valid prediction.",
                "model_id": selected_model,
            }), 200

        highest_vote_count = max(vote_counts.values())
        tied_labels = [
            label for label, count in vote_counts.items()
            if count == highest_vote_count
        ]

        if len(tied_labels) > 1:
            # Match the Hybrid 1 evaluation rule: v1.3.0 breaks voting ties.
            winning_label = member_predictions.get(runtime["tie_breaker"])
            if winning_label is None:
                winning_label = tied_labels[0]
        else:
            winning_label = tied_labels[0]

        # The common post-processing below expects a score vector aligned to labels.
        # A vote share of 0.70 requires at least 3 of the 4 models to agree.
        res = np.zeros(len(runtime["labels"]), dtype=np.float32)
        winning_index = runtime["labels"].index(winning_label)
        res[winning_index] = vote_counts[winning_label] / len(runtime["members"])

    else:
        return jsonify({"error": "Unsupported model runtime."}), 500
"""
        updated = replace_once(
            updated,
            inference_anchor,
            inference_code,
            "prediction inference branch",
        )

        # Save a backup before writing. If compilation fails, restore the original.
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        backup_path = ROOT / f"app.py.backup_hybrid_1_{timestamp}"
        shutil.copy2(APP_PATH, backup_path)

        APP_PATH.write_text(updated, encoding="utf-8")
        try:
            py_compile.compile(str(APP_PATH), doraise=True)
        except Exception:
            shutil.copy2(backup_path, APP_PATH)
            raise

        print("SUCCESS: Hybrid 1 has been integrated into app.py.")
        print(f"Backup created: {backup_path.name}")
        print("The existing Settings selector will list Hybrid 1 as experimental.")
        print("Production files and weights were not changed.")
        print("Restart SignSpeakPH, sign in as administrator, then open Settings.")
        print("Select: Hybrid 1 — Historical Ensemble (Experimental)")
        return 0

    except Exception as exc:
        print(f"ERROR: {exc}")
        print("No app.py changes were applied.")
        return 1


if __name__ == "__main__":
    sys.exit(main())
