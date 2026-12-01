import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter

# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

CANDIDATE_DIR = ROOT / "data" / "models" / "candidates" / "full_retrain_20261130_115924"

ERRORS_FILE = CANDIDATE_DIR / "validation_misclassified.csv"

OUTPUT_DIR = CANDIDATE_DIR / "visualizations"
GIF_DIR = OUTPUT_DIR / "animations"

SEQUENCE_LENGTH = 30
FEATURE_COUNT = 258

# Generate one GIF per misclassified recording.
FPS = 6

# Contact sheet frame positions.
CONTACT_FRAMES = [0, 14, 29]


# ============================================================
# MEDIAPIPE CONNECTIONS
# ============================================================

POSE_CONNECTIONS = [
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 7),
    (0, 4),
    (4, 5),
    (5, 6),
    (6, 8),
    (9, 10),
    (11, 12),
    (11, 13),
    (13, 15),
    (15, 17),
    (15, 19),
    (15, 21),
    (17, 19),
    (12, 14),
    (14, 16),
    (16, 18),
    (16, 20),
    (16, 22),
    (18, 20),
    (11, 23),
    (12, 24),
    (23, 24),
    (23, 25),
    (25, 27),
    (27, 29),
    (29, 31),
    (27, 31),
    (24, 26),
    (26, 28),
    (28, 30),
    (30, 32),
    (28, 32),
]

HAND_CONNECTIONS = [
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 4),
    (0, 5),
    (5, 6),
    (6, 7),
    (7, 8),
    (5, 9),
    (9, 10),
    (10, 11),
    (11, 12),
    (9, 13),
    (13, 14),
    (14, 15),
    (15, 16),
    (13, 17),
    (17, 18),
    (18, 19),
    (19, 20),
    (0, 17),
]


# ============================================================
# LANDMARK EXTRACTION
# ============================================================


def split_landmarks(frame):
    """
    Feature layout from the original notebook:

    Pose:       33 x 4 = 132
    Left hand:  21 x 3 = 63
    Right hand: 21 x 3 = 63

    Total: 258
    """

    if frame.shape != (FEATURE_COUNT,):
        raise ValueError(f"Invalid frame shape: {frame.shape}")

    pose = frame[:132].reshape(33, 4)
    left_hand = frame[132:195].reshape(21, 3)
    right_hand = frame[195:258].reshape(21, 3)

    return pose, left_hand, right_hand


def load_recording(folder):
    folder = Path(folder)

    files = sorted(
        folder.glob("*.npy"), key=lambda p: int(p.stem) if p.stem.isdigit() else p.stem
    )

    if len(files) != SEQUENCE_LENGTH:
        raise ValueError(
            f"{folder}: expected {SEQUENCE_LENGTH} frames, " f"found {len(files)}"
        )

    frames = []

    for file in files:
        frame = np.asarray(np.load(file, allow_pickle=False), dtype=np.float32)

        if frame.shape != (FEATURE_COUNT,):
            raise ValueError(f"Invalid frame: {file}")

        frames.append(frame)

    return np.stack(frames)


# ============================================================
# DRAWING FUNCTIONS
# ============================================================


def draw_skeleton(ax, points, connections, visibility=None):
    """
    Draw connected landmarks using normalized image coordinates.
    """

    if np.allclose(points, 0):
        return

    for start, end in connections:
        p1 = points[start]
        p2 = points[end]

        if visibility is not None:
            if visibility[start] < 0.15 or visibility[end] < 0.15:
                continue

        # Ignore missing landmarks.
        if np.allclose(p1[:2], 0) or np.allclose(p2[:2], 0):
            continue

        ax.plot([p1[0], p2[0]], [p1[1], p2[1]], linewidth=1.5)

    valid = ~np.all(np.isclose(points[:, :2], 0), axis=1)

    ax.scatter(points[valid, 0], points[valid, 1], s=10)


def draw_frame(ax, frame, frame_number, title=None):
    ax.clear()

    pose, left_hand, right_hand = split_landmarks(frame)

    # Body.
    draw_skeleton(ax, pose[:, :3], POSE_CONNECTIONS, visibility=pose[:, 3])

    # Left hand.
    draw_skeleton(ax, left_hand, HAND_CONNECTIONS)

    # Right hand.
    draw_skeleton(ax, right_hand, HAND_CONNECTIONS)

    ax.set_xlim(0, 1)
    ax.set_ylim(1, 0)
    ax.set_aspect("equal", adjustable="box")

    ax.set_xticks([])
    ax.set_yticks([])

    ax.set_facecolor("#f5f5f5")

    if title:
        ax.set_title(title, fontsize=9)
    else:
        ax.set_title(f"Frame {frame_number + 1}/{SEQUENCE_LENGTH}", fontsize=9)


# ============================================================
# ANIMATION GENERATION
# ============================================================


def generate_gif(row):
    actual = row["actual"]
    predicted = row["predicted"]
    confidence = float(row["confidence"])

    sequence_folder = Path(row["sequence_folder"])
    sequence_id = sequence_folder.name

    frames = load_recording(sequence_folder)

    fig, ax = plt.subplots(figsize=(6, 6))

    title = (
        f"Actual: {actual} | Predicted: {predicted}\n"
        f"Confidence: {confidence:.2%} | Recording: {sequence_id}"
    )

    def update(frame_number):
        draw_frame(
            ax,
            frames[frame_number],
            frame_number,
            title=f"{title}\nFrame {frame_number + 1}/30",
        )

    animation = FuncAnimation(
        fig, update, frames=SEQUENCE_LENGTH, interval=1000 // FPS, repeat=True
    )

    output_file = GIF_DIR / (f"{actual}_{sequence_id}_predicted_{predicted}.gif")

    animation.save(output_file, writer=PillowWriter(fps=FPS))

    plt.close(fig)

    print("GIF created:", output_file.name)


# ============================================================
# CONTACT SHEET GENERATION
# ============================================================


def generate_contact_sheet(rows):
    count = len(rows)

    fig, axes = plt.subplots(
        count, len(CONTACT_FRAMES), figsize=(10, max(16, count * 2.4))
    )

    if count == 1:
        axes = np.array([axes])

    for row_index, row in enumerate(rows):
        frames = load_recording(row["sequence_folder"])

        actual = row["actual"]
        predicted = row["predicted"]
        sequence_id = Path(row["sequence_folder"]).name

        for column_index, frame_number in enumerate(CONTACT_FRAMES):
            ax = axes[row_index, column_index]

            draw_frame(ax, frames[frame_number], frame_number)

            if column_index == 0:
                ax.set_ylabel(
                    f"{actual} #{sequence_id}\n" f"Predicted: {predicted}", fontsize=8
                )

            if row_index == 0:
                ax.set_title(f"Frame {frame_number + 1}", fontsize=10)

    fig.suptitle("SignSpeakPH - Misclassified Validation Recordings", fontsize=14)

    plt.tight_layout(rect=[0, 0, 1, 0.99])

    output_file = OUTPUT_DIR / "misclassified_contact_sheet.png"

    fig.savefig(output_file, dpi=160, bbox_inches="tight")

    plt.close(fig)

    print("\nContact sheet created:", output_file)


# ============================================================
# MAIN
# ============================================================


def main():
    if not ERRORS_FILE.exists():
        raise FileNotFoundError(f"Missing validation error report: {ERRORS_FILE}")

    GIF_DIR.mkdir(parents=True, exist_ok=True)

    with ERRORS_FILE.open("r", newline="", encoding="utf-8-sig") as file:
        all_errors = list(csv.DictReader(file))

    # Focus on the two classes being investigated.
    selected = [row for row in all_errors if row["actual"] in ("masaya", "saan")]

    if not selected:
        raise ValueError("No misclassified masaya or saan recordings found.")

    print("=" * 60)
    print("SIGNSPEAKPH - LANDMARK VISUAL DIAGNOSTIC")
    print("=" * 60)

    print("Recordings to visualize:", len(selected))
    print("Output folder:", OUTPUT_DIR)

    # Generate individual animations.
    for index, row in enumerate(selected, start=1):
        print(
            f"\n[{index}/{len(selected)}] "
            f'{row["actual"]} -> {row["predicted"]} '
            f'(sequence {Path(row["sequence_folder"]).name})'
        )

        generate_gif(row)

    # Generate one overview image.
    generate_contact_sheet(selected)

    print("\n" + "=" * 60)
    print("VISUALIZATION COMPLETED")
    print("=" * 60)

    print("GIF animations:", GIF_DIR)
    print("Contact sheet:", OUTPUT_DIR / "misclassified_contact_sheet.png")


if __name__ == "__main__":
    main()
