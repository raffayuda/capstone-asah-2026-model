"""Siapkan manifest dataset kekeruhan WaTur (Water Turbidity Dataset).

Dataset: https://github.com/lml418/WaTur-Water-Turbidity-Dataset

Skrip ini TIDAK menyalin gambar. Ia hanya memindai folder dataset lalu menulis
satu CSV manifest berisi path, level NTU, label turunan, split, dan segmen.
Trainer membaca manifest ini, sehingga gambar asli tetap di tempatnya.

Masalah utama dataset ini: frame dalam satu level adalah frame video berurutan
(mis. ``Formazine/10/1816.jpg``, ``1817.jpg``, ...). Split acak per gambar akan
membuat frame yang hampir identik masuk train dan test (leakage). Karena itu
split dilakukan per **segmen waktu**: tiap level dipotong menjadi beberapa
segmen kontigu, lalu segmen (bukan gambar) yang diacak ke train/val/test.

Contoh pemakaian (dari root project):

    python -m src.prepare_turbidity --data-dir data/raw/watur

Hasil default: ``data/processed/turbidity_manifest.csv``.
"""

from __future__ import annotations

import argparse
import csv
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

# Nama folder di repo -> level NTU yang tersedia.
DATASET_LEVELS: dict[str, list[str]] = {
    "formazine": ["0", "0.5", "1", "2.5", "4", "5", "7.5", "10", "40"],
    "kaolin": ["0", "1", "2.5", "4", "5", "7.5", "10", "40"],
    "clear_plastic": ["0", "1", "2.5", "4", "5", "7.5", "10", "40"],
    "text": ["0", "1", "2.5", "4", "5", "10", "40"],
}

DATASET_FOLDERS: dict[str, str] = {
    "formazine": "Formazine",
    "kaolin": "Kaolin",
    "clear_plastic": "Clear Plastic",
    "text": "Text",
}

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# Ambang mengikuti baku mutu air minum (WHO / Permenkes): 5 NTU.
BINARY_THRESHOLD_NTU = 5.0
# Tiga tingkat untuk laporan operasional. Batas 2.5 dan 5 jatuh tepat di antara
# level diskret dataset, sehingga tidak memecah satu level.
JERNIH_MAX_NTU = 2.5
WASPADA_MAX_NTU = 5.0


def _numeric_key(path: Path) -> tuple[int, str]:
    """Urutkan berdasarkan angka pada nama file (0, 1, 2, ..., 10, ...)."""

    match = re.search(r"(\d+)", path.stem)
    return (int(match.group(1)) if match else 10**9, path.name)


def scan_level(level_dir: Path) -> list[Path]:
    """Kumpulkan gambar pada satu level, baik folder flat maupun bersarang."""

    files = [
        path
        for path in level_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    ]
    return sorted(files, key=_numeric_key)


def split_into_segments(count: int, segments: int) -> list[tuple[int, int]]:
    """Bagi ``count`` item menjadi ``segments`` potongan kontigu sedekat mungkin."""

    if count <= 0:
        return []
    segments = max(1, min(segments, count))
    base, remainder = divmod(count, segments)
    bounds: list[tuple[int, int]] = []
    start = 0
    for index in range(segments):
        size = base + (1 if index < remainder else 0)
        bounds.append((start, start + size))
        start += size
    return bounds


def assign_segment_splits(
    segment_count: int,
    *,
    train_ratio: float,
    val_ratio: float,
    rng: random.Random,
) -> list[str]:
    """Acak urutan segmen lalu beri label train/val/test.

    Segmen (bukan frame) yang diacak, sehingga gambar yang bertetangga selalu
    berada di split yang sama.
    """

    order = list(range(segment_count))
    rng.shuffle(order)

    if segment_count >= 3:
        n_train = max(1, round(train_ratio * segment_count))
        n_val = max(1, round(val_ratio * segment_count))
        if n_train + n_val >= segment_count:
            n_train = segment_count - 2
            n_val = 1
    elif segment_count == 2:
        n_train, n_val = 1, 0
    else:
        n_train, n_val = 1, 0

    split_of_segment = ["test"] * segment_count
    for position, segment_index in enumerate(order):
        if position < n_train:
            split_of_segment[segment_index] = "train"
        elif position < n_train + n_val:
            split_of_segment[segment_index] = "val"
    return split_of_segment


def to_ntu(level: str) -> float:
    return float(level)


def binary_label(ntu: float) -> str:
    return "clean" if ntu <= BINARY_THRESHOLD_NTU else "dirty"


def three_class_label(ntu: float) -> str:
    if ntu <= JERNIH_MAX_NTU:
        return "jernih"
    if ntu <= WASPADA_MAX_NTU:
        return "waspada"
    return "keruh"


def build_manifest(
    data_dir: Path,
    *,
    datasets: list[str],
    split_datasets: set[str],
    segments: int,
    train_ratio: float,
    val_ratio: float,
    seed: int,
) -> tuple[list[dict[str, str]], dict[str, Counter]]:
    rng = random.Random(seed)
    rows: list[dict[str, str]] = []
    summary: dict[str, Counter] = defaultdict(Counter)

    for dataset in datasets:
        folder = data_dir / DATASET_FOLDERS[dataset]
        if not folder.exists():
            raise FileNotFoundError(
                f"Folder dataset tidak ditemukan: {folder}. "
                "Clone dulu: git clone --depth 1 "
                "https://github.com/lml418/WaTur-Water-Turbidity-Dataset.git data/raw/watur"
            )

        for level in DATASET_LEVELS[dataset]:
            level_dir = folder / level
            if not level_dir.exists():
                print(f"[warn] Level hilang: {level_dir}")
                continue

            files = scan_level(level_dir)
            if not files:
                print(f"[warn] Tidak ada gambar di {level_dir}")
                continue

            ntu = to_ntu(level)
            is_split = dataset in split_datasets

            if is_split:
                bounds = split_into_segments(len(files), segments)
                split_per_segment = assign_segment_splits(
                    len(bounds),
                    train_ratio=train_ratio,
                    val_ratio=val_ratio,
                    rng=rng,
                )
            else:
                bounds = [(0, len(files))]
                split_per_segment = ["external"]

            for segment_index, (start, end) in enumerate(bounds):
                split = split_per_segment[segment_index]
                block = f"{dataset}_{level}_s{segment_index:03d}"
                for path in files[start:end]:
                    rows.append(
                        {
                            "path": str(path.resolve()),
                            "dataset": dataset,
                            "level": level,
                            "ntu": f"{ntu:g}",
                            "split": split,
                            "segment": str(segment_index),
                            "block": block,
                            "class_binary": binary_label(ntu),
                            "class_3": three_class_label(ntu),
                        }
                    )
                summary[dataset][(level, split)] += end - start

    return rows, summary


def write_manifest(rows: list[dict[str, str]], output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "path",
        "dataset",
        "level",
        "ntu",
        "split",
        "segment",
        "block",
        "class_binary",
        "class_3",
    ]
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def print_summary(summary: dict[str, Counter], rows: list[dict[str, str]]) -> None:
    print(f"\nTotal gambar: {len(rows)}")
    for dataset, counter in summary.items():
        total = sum(counter.values())
        print(f"\n[{dataset}] {total} gambar")
        levels = sorted({level for level, _ in counter}, key=float)
        header = "  level | " + " | ".join(f"{s:>8}" for s in ("train", "val", "test", "external"))
        print(header)
        for level in levels:
            counts = [counter.get((level, s), 0) for s in ("train", "val", "test", "external")]
            print(f"  {level:>5} | " + " | ".join(f"{c:>8}" for c in counts))

    per_split = Counter(row["split"] for row in rows)
    print("\nRingkasan split: " + ", ".join(f"{k}={v}" for k, v in sorted(per_split.items())))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Buat manifest dataset kekeruhan WaTur.")
    parser.add_argument(
        "--data-dir",
        default="data/raw/watur",
        help="Folder hasil clone repo WaTur.",
    )
    parser.add_argument(
        "--out",
        default="data/processed/turbidity_manifest.csv",
        help="Path CSV manifest keluaran.",
    )
    parser.add_argument(
        "--datasets",
        default="formazine,kaolin,clear_plastic",
        help="Dataset yang dimasukkan ke manifest (dipisah koma).",
    )
    parser.add_argument(
        "--split-datasets",
        default="formazine",
        help="Dataset yang dipecah train/val/test. Sisanya ditandai external.",
    )
    parser.add_argument(
        "--segments",
        type=int,
        default=20,
        help=(
            "Jumlah segmen kontigu per level. Default 20 agar 70/15/15 jatuh bulat "
            "(14/3/3). Semakin kecil segmen, semakin ketat anti-leakage tetapi "
            "semakin banyak pasangan frame di batas segmen."
        ),
    )
    parser.add_argument("--train-ratio", type=float, default=0.70)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    datasets = [item.strip() for item in args.datasets.split(",") if item.strip()]
    split_datasets = {item.strip() for item in args.split_datasets.split(",") if item.strip()}

    unknown = set(datasets) - set(DATASET_FOLDERS)
    if unknown:
        raise ValueError(f"Dataset tidak dikenal: {sorted(unknown)}. Pilihan: {sorted(DATASET_FOLDERS)}")

    rows, summary = build_manifest(
        Path(args.data_dir),
        datasets=datasets,
        split_datasets=split_datasets,
        segments=args.segments,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        seed=args.seed,
    )

    output = Path(args.out)
    write_manifest(rows, output)
    print_summary(summary, rows)
    print(f"\n[ok] Manifest disimpan di {output}")


if __name__ == "__main__":
    main()
