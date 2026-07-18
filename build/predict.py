"""
predict.py

Real-time sign prediction from a webcam using the trained LSTM.

Slides a SEQUENCE_LENGTH-frame window over the live landmark stream and, once
the window is full, classifies it every frame. To keep predictions stable it
requires the model to be both confident (>= --threshold) and consistent (the
same label agreed on across the last few frames) before committing a word.

IMPORTANT: the window length is read from config.SEQUENCE_LENGTH so it always
matches what the model was trained on. Feeding a different length than the
training data will silently hurt accuracy — retrain if you change it.

Usage:
    python predict.py
    python predict.py --threshold 0.8 --camera 1
"""

import argparse
import time
from collections import deque

import cv2
import numpy as np
import torch

import config
from landmark_extractor import LandmarkExtractor
from train import SignLSTM  # reuse the exact architecture used for training


def load_model(device):
    """Rebuilds the model from the saved bundle and loads its weights."""
    path = f"{config.MODEL_DIR}/sign_lstm.pt"
    bundle = torch.load(path, map_location=device)
    hp = bundle["hparams"]
    model = SignLSTM(
        input_size=hp["input_size"],
        hidden_size=hp["hidden_size"],
        num_classes=len(bundle["labels"]),
        num_layers=hp["num_layers"],
        dropout=hp["dropout"],
    ).to(device)
    model.load_state_dict(bundle["state_dict"])
    model.eval()
    acc = bundle.get("test_accuracy")
    print(f"Loaded model from {path}"
          + (f"  (test acc {acc:.3f})" if acc is not None else ""))
    return model, bundle["labels"]


@torch.no_grad()
def classify(model, window, device):
    """window: list of SEQUENCE_LENGTH feature vectors -> softmax prob vector."""
    x = torch.from_numpy(np.stack(window).astype(np.float32))  # (T, F)
    x = x.unsqueeze(0).to(device)                              # (1, T, F)
    return torch.softmax(model(x), dim=1)[0].cpu().numpy()     # (num_classes,)


def main():
    p = argparse.ArgumentParser(description="Live sign prediction.")
    p.add_argument("--camera", type=int, default=0, help="webcam index")
    p.add_argument("--threshold", type=float, default=0.6,
                   help="min smoothed probability to show/commit a prediction")
    p.add_argument("--smooth", type=int, default=10,
                   help="how many recent frames to average probabilities over")
    p.add_argument("--margin", type=float, default=0.15,
                   help="hysteresis: a new word must beat the current one by "
                        "this much (in smoothed prob) before it replaces it")
    p.add_argument("--debug", action="store_true",
                   help="print the smoothed top-3 predictions to the console")
    args = p.parse_args()

    device = torch.device(
        "mps" if torch.backends.mps.is_available()
        else "cuda" if torch.cuda.is_available()
        else "cpu"
    )
    print(f"Device: {device}")

    model, labels = load_model(device)

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print(f"Could not open webcam {args.camera}.")
        return

    # Camera warmup (matches data_collector.py so the live feed behaves the same)
    for _ in range(30):
        cap.read()
        time.sleep(0.03)

    extractor = LandmarkExtractor(model_complexity=0)

    window = deque(maxlen=config.SEQUENCE_LENGTH)   # sliding feature buffer
    prob_hist = deque(maxlen=args.smooth)           # recent softmax vectors
    stable_label = ""                               # last committed word
    prev_time = time.time()
    last_debug = 0.0

    print("Running. Press Q to quit.")
    while True:
        ret, frame = cap.read()
        if not ret:
            continue

        # Flip + extract exactly like data collection did, so the live feature
        # distribution matches the training distribution.
        frame = cv2.flip(frame, 1)
        results, feature_vector = extractor.process_frame(frame)
        window.append(feature_vector)

        status, top2 = "...", ""
        if len(window) == config.SEQUENCE_LENGTH:
            prob_hist.append(classify(model, window, device))
            avg = np.mean(prob_hist, axis=0)          # smoothed probabilities
            order = np.argsort(avg)[::-1]
            idx, conf = int(order[0]), float(avg[order[0]])
            top2 = f"{labels[order[1]]} {avg[order[1]]:.2f}"

            if args.debug and time.time() - last_debug > 0.25:
                top3 = "  ".join(f"{labels[j]} {avg[j]:.2f}" for j in order[:3])
                print("top3:", top3)
                last_debug = time.time()

            # Hysteresis: only replace the committed word when a different label
            # is confident AND beats the current word by --margin. This is what
            # stops the flicker between look-alike signs (BAD/NOT, YOU/WE, ...).
            if conf >= args.threshold and labels[idx] != stable_label:
                cur = labels.index(stable_label) if stable_label in labels else None
                cur_prob = avg[cur] if cur is not None else 0.0
                if conf - cur_prob >= args.margin:
                    stable_label = labels[idx]
            status = (f"{labels[idx]}  ({conf:.2f})"
                      if conf >= args.threshold else f"... ({conf:.2f})")

        # ---- Overlay ------------------------------------------------------
        display = extractor.draw_landmarks(frame, results)

        buffering = len(window) < config.SEQUENCE_LENGTH
        head = (f"buffering {len(window)}/{config.SEQUENCE_LENGTH}"
                if buffering else status)
        cv2.putText(display, head, (30, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0,
                    (0, 200, 255) if buffering else (0, 255, 0), 2)
        cv2.putText(display, f"WORD: {stable_label}", (30, 110),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3)
        if top2:
            cv2.putText(display, f"2nd: {top2}", (30, 150),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (180, 180, 180), 2)

        curr_time = time.time()
        fps = 1 / (curr_time - prev_time) if curr_time != prev_time else 0
        prev_time = curr_time
        cv2.putText(display, f"FPS: {int(fps)}", (30, display.shape[0] - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2)

        cv2.imshow("Sign Prediction", display)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    extractor.close()
    print("Prediction session ended.")


if __name__ == "__main__":
    main()
