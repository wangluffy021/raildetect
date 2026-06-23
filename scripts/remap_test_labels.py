#!/usr/bin/env python3
"""Remap test-set class IDs from new standard to old (train/val) standard.

New (test):      0=fallen_tree, 1=pedestrian, 2=falling_rock, 3=wild_boar, 4=landslide
Old (train/val): 0=pedestrian,  1=falling_rock, 2=landslide,   3=wild_boar, 4=fallen_tree

Mapping new→old:  0→4, 1→0, 2→1, 3→3, 4→2
"""

from __future__ import annotations

import argparse
from pathlib import Path


# new class_id → old class_id
NEW_TO_OLD = {0: 4, 1: 0, 2: 1, 3: 3, 4: 2}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Remap test labels from new standard to old standard."
    )
    parser.add_argument(
        "--source-dir",
        type=str,
        default="data/test/label",
        help="Directory containing test labels (new standard).",
    )
    parser.add_argument(
        "--target-dir",
        type=str,
        default="data/test/label_remapped",
        help="Output directory for remapped labels (old standard).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    source = Path(args.source_dir)
    target = Path(args.target_dir)
    target.mkdir(parents=True, exist_ok=True)

    count = 0
    for label_path in sorted(source.glob("*.txt")):
        lines: list[str] = []
        for line in label_path.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            parts = stripped.split()
            old_cls = int(parts[0])
            if old_cls not in NEW_TO_OLD:
                print(f"[warn] {label_path.name}: unknown class_id {old_cls}, skipping line")
                continue
            parts[0] = str(NEW_TO_OLD[old_cls])
            lines.append(" ".join(parts))

        (target / label_path.name).write_text("\n".join(lines), encoding="utf-8")
        count += 1

    print(f"Remapped {count} label files → {target}")


if __name__ == "__main__":
    main()
