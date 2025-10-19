#!/usr/bin/env python3
"""Rebalance train/test split by moving 75% of current test annotations into train.

Features:
- Stratified by 'right' flag to preserve laterality distribution.
- Deterministic (seeded RNG) unless a different --seed is supplied.
- Creates timestamped backups of original files before modifying.
- Validates no model_id duplication between splits after move.
- Optionally exclude entries with empty keypoints (none currently, but kept for robustness).

Usage:
  python scripts/rebalance_split.py \
      --annotations-dir knee_annotations/9-19-25 \
      --train-file knees_train.json \
      --test-file knees_test.json \
      --move-frac 0.75 \
      --seed 42

Outputs a summary of counts before and after.
"""
from __future__ import annotations
import argparse
import json
import random
from pathlib import Path
from datetime import datetime
from typing import List, Dict, Any


def load_json(path: Path) -> List[Dict[str, Any]]:
    with path.open('r') as f:
        return json.load(f)


def save_json(path: Path, data: List[Dict[str, Any]]):
    with path.open('w') as f:
        json.dump(data, f, indent=2)
        f.write('\n')


def stats(name: str, data: List[Dict[str, Any]]) -> Dict[str, int]:
    total = len(data)
    empty = sum(1 for d in data if not d.get('keypoints'))
    right = sum(1 for d in data if d.get('right') is True)
    left = total - right
    return dict(split=name, total=total, empty=empty, right=right, left=left)


def choose_indices(items: List[Dict[str, Any]], move_frac: float, seed: int) -> List[int]:
    # Build stratified pools
    right_indices = [i for i, d in enumerate(items) if d.get('right') is True]
    left_indices = [i for i, d in enumerate(items) if d.get('right') is not True]
    random.Random(seed).shuffle(right_indices)
    random.Random(seed + 1).shuffle(left_indices)
    move_right = int(len(right_indices) * move_frac)
    move_left = int(len(left_indices) * move_frac)
    selected = right_indices[:move_right] + left_indices[:move_left]
    return sorted(selected)


def ensure_no_overlap(train: List[Dict[str, Any]], test: List[Dict[str, Any]]):
    train_ids = {d.get('model_id') for d in train}
    test_ids = {d.get('model_id') for d in test}
    overlap = train_ids & test_ids
    if overlap:
        raise RuntimeError(f"Found {len(overlap)} overlapping model_ids after rebalance: {sorted(list(overlap))[:10]} ...")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--annotations-dir', default='knee_annotations/9-19-25', help='Directory containing annotation JSON files.')
    ap.add_argument('--train-file', default='knees_train.json')
    ap.add_argument('--test-file', default='knees_test.json')
    ap.add_argument('--move-frac', type=float, default=0.75, help='Fraction of test set to move to train (applied per laterality).')
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--exclude-empty', action='store_true', help='Exclude items with empty keypoints from selection (default: only for robustness).')
    args = ap.parse_args()

    annotations_dir = Path(args.annotations_dir)
    train_path = annotations_dir / args.train_file
    test_path = annotations_dir / args.test_file

    if not train_path.exists() or not test_path.exists():
        raise FileNotFoundError('Train or test file not found at specified locations.')

    train = load_json(train_path)
    test = load_json(test_path)

    # Optionally filter out empties from selection; they remain in test unless also moved intentionally.
    selectable = [d for d in test if (d.get('keypoints') or not args.exclude_empty)]

    # Indices relative to 'selectable'; we need to map back to 'test'
    # Create mapping from selectable list index to original test index
    selectable_map = {i: idx for i, idx in enumerate(range(len(test)) if not args.exclude_empty else [i for i, d in enumerate(test) if d.get('keypoints')])}

    move_indices_in_selectable = choose_indices(selectable, args.move_frac, args.seed)
    # Convert to original test indices
    move_indices_original = sorted(selectable_map[i] for i in move_indices_in_selectable)

    to_move = [test[i] for i in move_indices_original]

    # Backup originals
    timestamp = datetime.utcnow().strftime('%Y%m%d-%H%M%S')
    backup_train = train_path.with_suffix(train_path.suffix + f'.bak-{timestamp}')
    backup_test = test_path.with_suffix(test_path.suffix + f'.bak-{timestamp}')
    save_json(backup_train, train)
    save_json(backup_test, test)

    # Perform move
    new_train = train + to_move
    remaining_test = [d for i, d in enumerate(test) if i not in set(move_indices_original)]

    # Sanity checks
    ensure_no_overlap(new_train, remaining_test)

    # Save
    save_json(train_path, new_train)
    save_json(test_path, remaining_test)

    # Report
    before = {'train': stats('train_before', train), 'test': stats('test_before', test)}
    after = {'train': stats('train_after', new_train), 'test': stats('test_after', remaining_test)}
    moved = stats('moved', to_move)

    summary = {
        'config': {
            'move_frac': args.move_frac,
            'seed': args.seed,
            'exclude_empty': args.exclude_empty,
        },
        'counts': {
            **before,
            **after,
            **{'moved': moved}
        }
    }
    print(json.dumps(summary, indent=2))

if __name__ == '__main__':
    main()
