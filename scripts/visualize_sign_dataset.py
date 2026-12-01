import matplotlib
import numpy as np

matplotlib.use("Agg")

from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "models" / "production" / "MP_Data" / "kamusta"
OUTPUT_DIR = ROOT / "data" / "models" / "inspection" / "kamusta"
GIF_DIR = OUTPUT_DIR / "animations"

GIF_DIR.mkdir(parents=True, exist_ok=True)

FPS = 6
FRAME_COUNT = 30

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


def draw_landmarks(ax, points, connections, color, visibility=None):
    valid = np.any(np.abs(points[:, :2]) > 1e-6, axis=1)

    for start, end in connections:
        if not valid[start] or not valid[end]:
            continue

        if visibility is not None:
            if visibility[start] < 0.15 or visibility[end] < 0.15:
                continue

        ax.plot(
            [points[start, 0], points[end, 0]],
            [points[start, 1], points[end, 1]],
            color=color,
            linewidth=1.7,
        )

    if np.any(valid):
        ax.scatter(points[valid, 0], points[valid, 1], color=color, s=13)


def draw_frame(ax, frame, number, sequence_id):
    ax.clear()

    pose = frame[:132].reshape(33, 4)
    left = frame[132:195].reshape(21, 3)
    right = frame[195:258].reshape(21, 3)

    draw_landmarks(ax, pose[:, :3], POSE_CONNECTIONS, "#DC2626", pose[:, 3])

    draw_landmarks(ax, left, HAND_CONNECTIONS, "#16A34A")

    draw_landmarks(ax, right, HAND_CONNECTIONS, "#2563EB")

    ax.set_xlim(0, 1)
    ax.set_ylim(1, 0)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_facecolor("#F5F5F5")

    ax.set_title(
        f"KAMUSTA | Sequence {sequence_id} | Frame {number + 1}/30", fontsize=10
    )


def inspect_sequence(folder):
    files = sorted(folder.glob("*.npy"), key=lambda p: int(p.stem))

    if len(files) != FRAME_COUNT:
        raise ValueError(f"{folder.name}: expected 30 frames, found {len(files)}")

    frames = []

    for file in files:
        data = np.asarray(np.load(file, allow_pickle=False), dtype=np.float32)

        if data.shape != (258,) or not np.isfinite(data).all():
            raise ValueError(f"Invalid data: {file}")

        frames.append(data)

    return np.stack(frames)


def get_hand_type(frames):
    left_count = 0
    right_count = 0

    for frame in frames:
        left = frame[132:195]
        right = frame[195:258]

        if np.any(np.abs(left) > 1e-6):
            left_count += 1

        if np.any(np.abs(right) > 1e-6):
            right_count += 1

    if left_count >= 24 and right_count < 5:
        return "LEFT"
    if right_count >= 24 and left_count < 5:
        return "RIGHT"
    if left_count >= 24 and right_count >= 24:
        return "BOTH"

    return "MIXED"


def create_gif(frames, sequence_id, hand_type):
    fig, ax = plt.subplots(figsize=(7, 7))

    def update(number):
        draw_frame(ax, frames[number], number, sequence_id)

    animation = FuncAnimation(
        fig, update, frames=FRAME_COUNT, interval=1000 // FPS, repeat=True
    )

    output = GIF_DIR / f"kamusta_{sequence_id}_{hand_type}.gif"

    animation.save(output, writer=PillowWriter(fps=FPS))

    plt.close(fig)
    return output


def create_overview(records):
    columns = 10
    rows = (len(records) + columns - 1) // columns

    fig, axes = plt.subplots(rows, columns, figsize=(20, rows * 2.1))

    axes = np.asarray(axes).reshape(rows, columns)

    for index, (sequence_id, frames, hand_type) in enumerate(records):
        ax = axes[index // columns, index % columns]

        frame = frames[14]
        pose = frame[:132].reshape(33, 4)
        left = frame[132:195].reshape(21, 3)
        right = frame[195:258].reshape(21, 3)

        draw_landmarks(ax, pose[:, :3], POSE_CONNECTIONS, "#DC2626", pose[:, 3])
        draw_landmarks(ax, left, HAND_CONNECTIONS, "#16A34A")
        draw_landmarks(ax, right, HAND_CONNECTIONS, "#2563EB")

        ax.set_xlim(0, 1)
        ax.set_ylim(1, 0)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(f"#{sequence_id} - {hand_type}", fontsize=8)
        ax.set_facecolor("#F5F5F5")

    for index in range(len(records), rows * columns):
        axes[index // columns, index % columns].axis("off")

    fig.suptitle("SignSpeakPH - KAMUSTA Landmark Overview (Frame 15)", fontsize=16)

    plt.tight_layout()
    output = OUTPUT_DIR / "kamusta_overview.png"
    fig.savefig(output, dpi=140, bbox_inches="tight")
    plt.close(fig)

    return output


def main():
    folders = sorted(
        [p for p in DATA_DIR.iterdir() if p.is_dir()], key=lambda p: int(p.name)
    )

    records = []
    summary = Counter()

    print(f"Found {len(folders)} recordings.")
    print("Generating landmark GIFs...\n")

    for index, folder in enumerate(folders, 1):
        frames = inspect_sequence(folder)
        hand_type = get_hand_type(frames)

        records.append((folder.name, frames, hand_type))
        summary[hand_type] += 1

        output = create_gif(frames, folder.name, hand_type)

        print(
            f"[{index}/{len(folders)}] "
            f"Sequence {folder.name}: {hand_type} -> {output.name}"
        )

    overview = create_overview(records)

    print("\n========== COMPLETED ==========")
    print(f"Total GIFs: {len(records)}")

    for hand, count in sorted(summary.items()):
        print(f"{hand}: {count}")

    print(f"\nGIF folder: {GIF_DIR}")
    print(f"Overview: {overview}")


if __name__ == "__main__":
    main()
