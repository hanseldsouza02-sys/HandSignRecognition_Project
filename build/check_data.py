"""
check_data.py

Sanity-checks the collected data/sequences dataset for LSTM training.
Reports structural integrity, class balance, missing-landmark rates,
temporal dynamics, duplicates, and value sanity — everything that
typically decides whether sequence data is trainable.

Usage:
    python check_data.py
"""

import os
import numpy as np
import config

# Feature-vector layout (see landmark_extractor.py)
POSE = slice(0, 132)          # 33 pts x (x,y,z,visibility)
LHAND = slice(132, 195)       # 21 pts x (x,y,z)
RHAND = slice(195, 258)       # 21 pts x (x,y,z)

EXP_SHAPE = (config.SEQUENCE_LENGTH, config.FEATURE_VECTOR_SIZE)


def load_all():
    """Loads every .npy into memory, recording any structural problems."""
    data = {}          # label -> list of (filename, array)
    problems = []
    for label in config.LABELS:
        folder = os.path.join(config.DATA_DIR, label)
        data[label] = []
        if not os.path.isdir(folder):
            problems.append(f"MISSING FOLDER: {label}")
            continue
        for fn in sorted(f for f in os.listdir(folder) if f.endswith(".npy")):
            path = os.path.join(folder, fn)
            try:
                arr = np.load(path)
            except Exception as e:
                problems.append(f"UNREADABLE: {label}/{fn} -> {e}")
                continue
            if arr.shape != EXP_SHAPE:
                problems.append(f"BAD SHAPE: {label}/{fn} -> {arr.shape} (want {EXP_SHAPE})")
            if not np.issubdtype(arr.dtype, np.floating):
                problems.append(f"BAD DTYPE: {label}/{fn} -> {arr.dtype}")
            if np.isnan(arr).any():
                problems.append(f"HAS NaN: {label}/{fn}")
            if np.isinf(arr).any():
                problems.append(f"HAS Inf: {label}/{fn}")
            data[label].append((fn, arr))
    return data, problems


def frame_hands_present(arr):
    """Per-frame boolean: is at least one hand detected (non-zero block)?"""
    left = np.any(arr[:, LHAND] != 0, axis=1)
    right = np.any(arr[:, RHAND] != 0, axis=1)
    return left, right


def main():
    print(f"Dataset root: {config.DATA_DIR}")
    print(f"Expected per sequence: {EXP_SHAPE}  ({config.SAMPLES_PER_SIGN} samples/sign)\n")

    data, problems = load_all()

    # ---- 1. Class balance & structure ----
    print("=" * 60)
    print("1. CLASS BALANCE & STRUCTURE")
    print("=" * 60)
    counts = {lbl: len(v) for lbl, v in data.items()}
    total = sum(counts.values())
    lo = min(counts.values()) if counts else 0
    hi = max(counts.values()) if counts else 0
    print(f"Classes: {len(config.LABELS)} | Total sequences: {total}")
    print(f"Samples/class: min={lo}, max={hi}, "
          f"{'BALANCED' if lo == hi else 'IMBALANCED'}")
    under = {l: c for l, c in counts.items() if c < config.SAMPLES_PER_SIGN}
    if under:
        print(f"Under-target classes: {under}")

    # ---- 2. Structural problems ----
    print("\n" + "=" * 60)
    print("2. STRUCTURAL INTEGRITY")
    print("=" * 60)
    if problems:
        print(f"{len(problems)} problem(s) found:")
        for p in problems[:40]:
            print("  -", p)
    else:
        print("No shape/dtype/NaN/Inf problems. All sequences are (30, 258) float.")

    # Gather all arrays for global stats
    all_arrays = [arr for v in data.values() for _, arr in v]
    if not all_arrays:
        print("\nNo data loaded — aborting.")
        return
    stacked = np.stack(all_arrays)  # (N, 30, 258)

    # ---- 3. Landmark-detection quality ----
    print("\n" + "=" * 60)
    print("3. LANDMARK DETECTION QUALITY (hands are critical for signing)")
    print("=" * 60)
    print(f"{'SIGN':<12}{'no-hand%':>10}{'1+hand%':>10}{'2-hand%':>10}{'pose-miss%':>12}")
    worst = []
    for label in config.LABELS:
        seqs = [a for _, a in data[label]]
        if not seqs:
            continue
        s = np.stack(seqs)                       # (n,30,258)
        left = np.any(s[:, :, LHAND] != 0, axis=2)
        right = np.any(s[:, :, RHAND] != 0, axis=2)
        nohand = np.mean(~(left | right)) * 100
        onehand = np.mean(left | right) * 100
        twohand = np.mean(left & right) * 100
        pose_miss = np.mean(~np.any(s[:, :, POSE] != 0, axis=2)) * 100
        print(f"{label:<12}{nohand:>9.1f}%{onehand:>9.1f}%{twohand:>9.1f}%{pose_miss:>11.1f}%")
        worst.append((nohand, label))
    worst.sort(reverse=True)
    print("\nSigns with the most frames missing BOTH hands (review these):")
    for nh, lbl in worst[:5]:
        flag = "  <-- suspicious" if nh > 30 else ""
        print(f"  {lbl:<12}{nh:5.1f}% no-hand frames{flag}")

    # ---- 4. Temporal dynamics (LSTM needs motion, not frozen frames) ----
    print("\n" + "=" * 60)
    print("4. TEMPORAL DYNAMICS")
    print("=" * 60)
    # Mean per-sequence variation across time (std over frames, averaged over features)
    temporal_std = stacked.std(axis=1).mean(axis=1)   # (N,)
    print(f"Per-sequence temporal std: mean={temporal_std.mean():.4f}, "
          f"min={temporal_std.min():.4f}, max={temporal_std.max():.4f}")
    frozen = int(np.sum(temporal_std < 1e-4))
    print(f"Near-frozen sequences (no motion, temporal std < 1e-4): {frozen}")

    # ---- 5. Duplicate detection ----
    print("\n" + "=" * 60)
    print("5. DUPLICATE / IDENTICAL SEQUENCES")
    print("=" * 60)
    flat = stacked.reshape(stacked.shape[0], -1)
    # hash rows to find exact duplicates cheaply
    seen = {}
    dups = 0
    for i, row in enumerate(flat):
        h = hash(row.tobytes())
        if h in seen:
            dups += 1
        else:
            seen[h] = i
    print(f"Exact-duplicate sequences: {dups}")

    # ---- 6. Value range / normalization sanity ----
    print("\n" + "=" * 60)
    print("6. VALUE RANGE (post-normalization sanity)")
    print("=" * 60)
    print(f"Global min={stacked.min():.3f}, max={stacked.max():.3f}, "
          f"mean={stacked.mean():.4f}, std={stacked.std():.4f}")
    outlier = np.mean(np.abs(stacked) > 10) * 100
    print(f"Fraction of |value| > 10 (possible bad normalization): {outlier:.3f}%")
    dead = int(np.sum(stacked.reshape(-1, 258).std(axis=0) < 1e-8))
    print(f"Dead features (zero variance across whole dataset): {dead}/258")

    # ---- Verdict ----
    print("\n" + "=" * 60)
    print("VERDICT")
    print("=" * 60)
    ok = True
    def check(cond, good, bad):
        nonlocal ok
        print(("  [PASS] " if cond else "  [WARN] ") + (good if cond else bad))
        ok = ok and cond
    check(not problems, "All sequences structurally valid.",
          f"{len(problems)} structural problem(s) — fix before training.")
    check(lo == hi and lo == config.SAMPLES_PER_SIGN,
          "Classes perfectly balanced.", "Class imbalance present.")
    check(frozen == 0, "No frozen sequences.", f"{frozen} frozen sequence(s).")
    check(dups == 0, "No duplicate sequences.", f"{dups} duplicate(s).")
    check(outlier < 1.0, "Values in a healthy range.",
          "Many extreme values — check normalization.")
    max_nohand = worst[0][0] if worst else 0
    check(max_nohand < 50, "Hand detection acceptable across signs.",
          f"Some signs miss both hands in >{max_nohand:.0f}% of frames.")
    print("\n" + ("READY FOR LSTM TRAINING." if ok
                  else "USABLE, but review the warnings above first."))


if __name__ == "__main__":
    main()
