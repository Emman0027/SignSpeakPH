"""
Hybrid 1 - Historical Model Ensemble Evaluator

Combines v1.0.0, v1.1.0, v1.2.0, and v1.3.0
using majority voting.

Does not modify production models.
"""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
import tensorflow as tf

ROOT = Path(__file__).resolve().parents[1]

MODEL_DIR = ROOT / "data" / "models" / "production"
DATASET_DIR = MODEL_DIR / "MP_Data"

MODEL_VERSIONS = [
    "v1.0.0",
    "v1.1.0",
    "v1.2.0",
    "v1.3.0",
]

SEQUENCE_LENGTH = 30
FEATURE_COUNT = 258

OUTPUT_DIR = ROOT / "data" / "models" / "hybrid_1"


def load_labels(path):
    with open(path, "r", encoding="utf-8") as file:
        data = json.load(file)

    if isinstance(data, list):
        labels = data

    elif isinstance(data, dict):
        labels = data.get("labels") or data.get("actions") or data.get("classes")

        if labels is None:
            raise ValueError(f"No labels/actions/classes found in {path}")

    else:
        raise ValueError(f"Unsupported labels format: {path}")

    if isinstance(labels, dict):
        try:
            labels = [
                labels[str(i)] if str(i) in labels else labels[i]
                for i in range(len(labels))
            ]
        except (KeyError, TypeError):
            raise ValueError(f"Invalid label mapping in {path}")

    if not labels or not all(isinstance(x, str) for x in labels):
        raise ValueError(f"Invalid label list in {path}")

    return labels


def load_models():
    models = []

    for version in MODEL_VERSIONS:
        model_path = MODEL_DIR / f"action_{version}.tflite"
        labels_path = MODEL_DIR / f"labels_{version}.json"

        if not model_path.exists():
            raise FileNotFoundError(model_path)

        if not labels_path.exists():
            raise FileNotFoundError(labels_path)

        labels = load_labels(labels_path)

        interpreter = tf.lite.Interpreter(model_path=str(model_path))
        interpreter.allocate_tensors()

        input_details = interpreter.get_input_details()
        output_details = interpreter.get_output_details()

        input_shape = tuple(input_details[0]["shape"])
        output_shape = tuple(output_details[0]["shape"])

        if input_shape != (1, SEQUENCE_LENGTH, FEATURE_COUNT):
            raise ValueError(f"{version} has incompatible input shape: {input_shape}")

        if output_shape[-1] != len(labels):
            raise ValueError(f"{version}: output count does not match labels.")

        models.append(
            {
                "version": version,
                "labels": labels,
                "interpreter": interpreter,
                "input": input_details[0],
                "output": output_details[0],
            }
        )

        print(f"Loaded {version}: " f"{len(labels)} classes")

    return models


def prepare_input(sequence, input_details):
    dtype = input_details["dtype"]
    values = np.asarray(sequence, dtype=np.float32)

    if np.issubdtype(dtype, np.integer):
        scale, zero_point = input_details["quantization"]

        if scale <= 0:
            raise ValueError("Invalid input quantization scale.")

        values = np.round(values / scale + zero_point)
        values = np.clip(values, np.iinfo(dtype).min, np.iinfo(dtype).max)

    return values.astype(dtype).reshape(1, SEQUENCE_LENGTH, FEATURE_COUNT)


def predict(model, sequence):
    interpreter = model["interpreter"]
    input_details = model["input"]
    output_details = model["output"]

    input_data = prepare_input(sequence, input_details)

    interpreter.set_tensor(input_details["index"], input_data)
    interpreter.invoke()

    probabilities = interpreter.get_tensor(output_details["index"])[0]

    if np.issubdtype(probabilities.dtype, np.integer):
        scale, zero_point = output_details["quantization"]

        if scale > 0:
            probabilities = (probabilities.astype(np.float32) - zero_point) * scale

    probabilities = probabilities.astype(np.float32)

    predicted_index = int(np.argmax(probabilities))

    return {
        "label": model["labels"][predicted_index],
        "confidence": float(probabilities[predicted_index]),
    }


def load_dataset(dataset_path):
    samples = []

    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset folder not found: {dataset_path}")

    for class_folder in sorted(dataset_path.iterdir()):
        if not class_folder.is_dir():
            continue

        class_name = class_folder.name

        for sequence_folder in sorted(class_folder.iterdir()):
            if not sequence_folder.is_dir():
                continue

            frame_files = sorted(sequence_folder.glob("*.npy"))

            if len(frame_files) != SEQUENCE_LENGTH:
                continue

            try:
                frames = [np.load(frame_file) for frame_file in frame_files]

                sequence = np.asarray(frames, dtype=np.float32)

                if sequence.shape != (SEQUENCE_LENGTH, FEATURE_COUNT):
                    print(f"Skipping invalid sequence: {sequence_folder}")
                    continue

                samples.append(
                    {
                        "actual": class_name,
                        "sequence": sequence,
                        "source": str(sequence_folder.relative_to(ROOT)),
                    }
                )

            except Exception as error:
                print(f"Skipping {sequence_folder}: {error}")

    if not samples:
        raise ValueError("No valid 30-frame sequences were found.")

    return samples


def majority_vote(predictions):
    votes = Counter(prediction["label"] for prediction in predictions.values())

    highest_vote_count = max(votes.values())

    winners = [label for label, count in votes.items() if count == highest_vote_count]

    if len(winners) == 1:
        return winners[0], False

    # Deterministic tie-break: use the newest model's prediction.
    return predictions["v1.3.0"]["label"], True


def evaluate(models, samples):
    results = []
    model_correct = Counter()
    ensemble_correct = 0
    tie_count = 0

    for index, sample in enumerate(samples, start=1):
        actual = sample["actual"]
        sequence = sample["sequence"]

        predictions = {}

        for model in models:
            version = model["version"]

            predictions[version] = predict(model, sequence)

            if predictions[version]["label"] == actual:
                model_correct[version] += 1

        hybrid_prediction, was_tie = majority_vote(predictions)

        if was_tie:
            tie_count += 1

        correct = hybrid_prediction == actual

        if correct:
            ensemble_correct += 1

        row = {
            "actual": actual,
            "hybrid_1_prediction": hybrid_prediction,
            "correct": correct,
            "tie_break_used": was_tie,
            "source": sample["source"],
        }

        for version, prediction in predictions.items():
            row[f"{version}_prediction"] = prediction["label"]
            row[f"{version}_confidence"] = round(prediction["confidence"], 6)

        results.append(row)

        if index % 25 == 0 or index == len(samples):
            print(f"Evaluated {index}/{len(samples)} sequences")

    total = len(samples)

    report = {
        "hybrid_name": "Hybrid 1",
        "method": "Majority voting",
        "models": MODEL_VERSIONS,
        "dataset": str(DATASET_DIR),
        "total_sequences": total,
        "tie_break_count": tie_count,
        "results": {},
    }

    for version in MODEL_VERSIONS:
        report["results"][version] = {
            "correct": model_correct[version],
            "accuracy": round(model_correct[version] / total * 100, 2),
        }

    report["results"]["Hybrid 1"] = {
        "correct": ensemble_correct,
        "accuracy": round(ensemble_correct / total * 100, 2),
    }

    return report, results


def save_results(report, rows):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    report_path = OUTPUT_DIR / "hybrid_1_evaluation.json"
    csv_path = OUTPUT_DIR / "hybrid_1_predictions.csv"

    with open(report_path, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    if rows:
        with open(csv_path, "w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    print("\nEvaluation report saved:")
    print(report_path)
    print(csv_path)


def main():
    parser = argparse.ArgumentParser(description="Evaluate the Hybrid 1 ensemble.")
    parser.add_argument(
        "--dataset",
        type=Path,
        default=DATASET_DIR,
        help="Dataset folder containing class/sequence/frame.npy",
    )
    args = parser.parse_args()

    print("=" * 55)
    print("HYBRID 1 - MODEL ENSEMBLE EVALUATION")
    print("=" * 55)

    models = load_models()
    samples = load_dataset(args.dataset)

    print(f"\nTotal valid sequences: {len(samples)}")
    print("\nStarting evaluation...\n")

    report, rows = evaluate(models, samples)

    save_results(report, rows)

    print("\n" + "=" * 55)
    print("EVALUATION RESULTS")
    print("=" * 55)

    for name, result in report["results"].items():
        print(
            f"{name:12} "
            f"{result['accuracy']:6.2f}% "
            f"({result['correct']}/{report['total_sequences']})"
        )

    print(f"\nTie-breaks: {report['tie_break_count']}")
    print("\nHybrid 1 evaluation completed.")


if __name__ == "__main__":
    main()
