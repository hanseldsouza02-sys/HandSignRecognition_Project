"""
data_collector.py

Records N samples per sign, extracts landmarks via LandmarkExtractor,
and saves each sample as a (SEQUENCE_LENGTH, 258) .npy sequence.

Usage:
    python data_collector.py                # record all signs in config.LABELS
    python data_collector.py --sign HELLO   # record only one sign
    python data_collector.py --start-from WANT   # resume from a specific sign
"""

import os
import cv2
import time
import argparse
import numpy as np

import config
from landmark_extractor import LandmarkExtractor


def ensure_dirs():
    """Creates data/sequences/<SIGN>/ folders for every label."""
    os.makedirs(config.DATA_DIR, exist_ok=True)
    for label in config.LABELS:
        os.makedirs(os.path.join(config.DATA_DIR, label), exist_ok=True)


def existing_sample_count(label):
    """Counts .npy files already recorded for this sign (for resuming)."""
    folder = os.path.join(config.DATA_DIR, label)
    return len([f for f in os.listdir(folder) if f.endswith(".npy")])


def countdown(cap, extractor, seconds, message):
    """Shows a countdown on screen so you can prepare."""
    start = time.time()
    while True:
        elapsed = time.time() - start
        remaining = seconds - int(elapsed)
        if remaining <= 0:
            return
        ret, frame = cap.read()
        if not ret:
            continue
        frame = cv2.flip(frame, 1)
        results, _ = extractor.process_frame(frame)
        display = extractor.draw_landmarks(frame, results)

        cv2.putText(display, message, (30, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
        cv2.putText(display, f"Starting in {remaining}...", (30, 110),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)
        cv2.imshow("Data Collector", display)
        cv2.waitKey(1)


def record_one_sample(cap, extractor, label, sample_idx, samples_per_sign):
    """Records SEQUENCE_LENGTH frames while user signs, returns feature array."""
    sequence = []
    frame_idx = 0

    while frame_idx < config.SEQUENCE_LENGTH:
        ret, frame = cap.read()
        if not ret:
            continue
        frame = cv2.flip(frame, 1)

        results, feature_vector = extractor.process_frame(frame)
        sequence.append(feature_vector)
        frame_idx += 1

        display = extractor.draw_landmarks(frame, results)

        # On-screen status
        cv2.putText(display, f"RECORDING: {label}", (30, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3)
        cv2.putText(display, f"Sample {sample_idx+1}/{samples_per_sign}",
                    (30, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(display, f"Frame {frame_idx}/{config.SEQUENCE_LENGTH}",
                    (30, 130), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        cv2.imshow("Data Collector", display)

        # Allow early quit
        if cv2.waitKey(1) & 0xFF == ord('q'):
            return None

    return np.array(sequence)


def wait_for_key(cap, extractor, message):
    """Idle screen — waits for user to press SPACE to continue, or Q to quit."""
    while True:
        ret, frame = cap.read()
        if not ret:
            continue
        frame = cv2.flip(frame, 1)
        results, _ = extractor.process_frame(frame)
        display = extractor.draw_landmarks(frame, results)

        cv2.putText(display, message, (30, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        cv2.putText(display, "SPACE = continue   |   S = skip sign   |   Q = quit",
                    (30, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        cv2.imshow("Data Collector", display)
        key = cv2.waitKey(1) & 0xFF
        if key == ord(' '):
            return "continue"
        if key == ord('s'):
            return "skip"
        if key == ord('q'):
            return "quit"


def collect_for_sign(cap, extractor, label, samples_per_sign):
    """Records samples_per_sign samples for one sign."""
    already = existing_sample_count(label)
    if already >= samples_per_sign:
        print(f"[{label}] Already has {already} samples — skipping.")
        return "done"

    print(f"\n=== Sign: {label}  (existing: {already}/{samples_per_sign}) ===")
    action = wait_for_key(cap, extractor,
                          f"Next sign: {label}   (press SPACE when ready)")
    if action == "quit":
        return "quit"
    if action == "skip":
        return "skip"

    for sample_idx in range(already, samples_per_sign):
        countdown(cap, extractor, 3, f"Get ready to sign: {label}")

        sequence = record_one_sample(cap, extractor, label, sample_idx,
                                     samples_per_sign)
        if sequence is None:
            print("Quit requested mid-sample.")
            return "quit"

        # Save sample
        save_path = os.path.join(
            config.DATA_DIR, label, f"{label}_{sample_idx:03d}.npy"
        )
        np.save(save_path, sequence)
        print(f"  Saved {save_path}  shape={sequence.shape}")

        # Brief rest between samples so you can reset your hands
        rest_start = time.time()
        while time.time() - rest_start < 1.5:
            ret, frame = cap.read()
            if not ret:
                continue
            frame = cv2.flip(frame, 1)
            cv2.putText(frame, "Rest...", (30, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
            cv2.imshow("Data Collector", frame)
            cv2.waitKey(1)

    return "done"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sign", type=str, default=None,
                        help="Record only this one sign (must match a label)")
    parser.add_argument("--start-from", type=str, default=None,
                        help="Skip signs before this label")
    parser.add_argument("--samples", type=int, default=config.SAMPLES_PER_SIGN,
                        help="How many samples to record for the chosen sign(s). "
                             "Use a higher value for REST (e.g. --samples 60) "
                             "since it needs more variety.")
    args = parser.parse_args()

    ensure_dirs()

    cap = cv2.VideoCapture(0)
    # cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    # cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    if not cap.isOpened():
        print("Could not open webcam.")
        return

    # Camera warmup
    for _ in range(30):
        cap.read()
        time.sleep(0.03)

    extractor = LandmarkExtractor(model_complexity=0)

    # Decide which signs to record
    if args.sign:
        if args.sign not in config.LABELS:
            print(f"Sign '{args.sign}' not in config.LABELS.")
            cap.release()
            return
        labels_to_record = [args.sign]
    elif args.start_from:
        if args.start_from not in config.LABELS:
            print(f"Sign '{args.start_from}' not in config.LABELS.")
            cap.release()
            return
        start_idx = config.LABELS.index(args.start_from)
        labels_to_record = config.LABELS[start_idx:]
    else:
        labels_to_record = config.LABELS

    for label in labels_to_record:
        result = collect_for_sign(cap, extractor, label, args.samples)
        if result == "quit":
            break

    cap.release()
    cv2.destroyAllWindows()
    extractor.close()
    print("\nData collection session ended.")


if __name__ == "__main__":
    main()
    