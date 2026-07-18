"""
predict_sentence.py

Real-time SENTENCE recognition built on top of the word-level LSTM.

The model itself still classifies one isolated sign per 30-frame window (exactly
as in predict.py). What is new here is a small state machine on top that turns a
stream of signs into a sentence:

    sign a word  ->  rest (hands still / lowered)  ->  sign the next word  ->  ...

Each "sign then rest" cycle commits one word, and committed words are appended
to a running sentence buffer. So signing  I ... WANT ... WATER  produces the
sentence "I WANT WATER".

Why segment on rest?
    Every training clip is a single isolated sign recorded with a rest before and
    after it. Committing a word only at the END of an active gesture (when you
    return to rest) means the window we trust is the one that best matches that
    training distribution, and it naturally separates one word from the next --
    including repeated words like "GO GO".

Word boundary = the hands stop moving (or leave the frame) for a short moment.

Usage:
    python predict_sentence.py
    python predict_sentence.py --threshold 0.7 --camera 1 --debug

Keys (while the window is focused):
    SPACE / C  clear the sentence
    BACKSPACE  delete the last word
    Q          quit
"""

import argparse
import threading
import time
from collections import deque

import cv2
import numpy as np
import torch

import config
from landmark_extractor import LandmarkExtractor
from train import SignLSTM  # reuse the exact architecture used for training

# --- Feature-vector layout (see landmark_extractor.py) ---------------------- #
# pose = 132 values, then left hand = 63, then right hand = 63.
HAND_START = 132  # first index of the (left+right) hand block; used for motion.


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


def hand_motion(prev_vec, curr_vec):
    """Mean absolute change of the hand landmarks between two frames.

    High while a sign is being performed, near zero when the hands are held
    still or are absent (both hand blocks are zeros when no hand is detected).
    """
    if prev_vec is None:
        return 0.0
    return float(np.mean(np.abs(curr_vec[HAND_START:] - prev_vec[HAND_START:])))


def hands_present(vec):
    """True if at least one hand was detected this frame."""
    return bool(np.any(vec[HAND_START:] != 0.0))


def main():
    p = argparse.ArgumentParser(description="Live sign-language sentence builder.")
    p.add_argument("--camera", type=int, default=0, help="webcam index")
    p.add_argument("--threshold", type=float, default=0.6,
                   help="min smoothed probability to commit a word")
    p.add_argument("--smooth", type=int, default=8,
                   help="how many recent frames to average probabilities over")
    p.add_argument("--motion-thresh", type=float, default=0.006,
                   help="hand-motion below this counts as 'resting'. Raise it if "
                        "words never commit; lower it if they commit too eagerly")
    p.add_argument("--rest-frames", type=int, default=6,
                   help="consecutive resting frames that end a sign and commit it")
    p.add_argument("--min-active", type=int, default=10,
                   help="a gesture must be active at least this many frames before "
                        "it can commit a word (filters out brief twitches)")
    p.add_argument("--arm-frames", type=int, default=10,
                   help="after a word commits, this many consecutive REST/idle "
                        "frames must pass before the next word can commit. Raise it "
                        "if one sign repeats itself; lower it if you have to pause "
                        "too long between words")
    p.add_argument("--debug", action="store_true",
                   help="print state + smoothed top-3 predictions to the console")
    p.add_argument("--no-translate", action="store_true",
                   help="disable the Claude gloss->English translation (press T)")
    args = p.parse_args()

    device = torch.device(
        "mps" if torch.backends.mps.is_available()
        else "cuda" if torch.cuda.is_available()
        else "cpu"
    )
    print(f"Device: {device}")

    model, labels = load_model(device)

    # Gloss -> natural English via the Claude API. Optional: if the key is unset
    # or the SDK import fails, the app still runs as a gloss recognizer; only the
    # T-to-translate feature is disabled.
    translator = None
    if not args.no_translate:
        try:
            from gloss_to_text import GlossTranslator
            translator = GlossTranslator()
            print("Translation ready — press T to turn the gloss into English.")
        except Exception as e:
            print(f"Translation disabled ({e}).")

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

    # --- Sentence state machine -------------------------------------------- #
    # IDLE   : hands resting, waiting for the next sign to begin.
    # ACTIVE : a sign is in progress; we track the best word seen so far and
    #          commit it once the hands return to rest.
    sentence = []                 # committed words
    state = "IDLE"
    active_frames = 0             # signing frames accumulated in this gesture
    rest_run = 0                  # consecutive resting frames
    prob_sum = np.zeros(len(labels), dtype=np.float64)  # summed probs this gesture
    armed = True                  # may the next gesture commit a word?
                                  # cleared after a commit, re-armed only after a
                                  # SUSTAINED rest (stops one held or repetitive
                                  # sign from committing over and over)
    idle_run = 0                  # consecutive REST/idle frames while in IDLE

    # --- Translation state (updated from a background thread) --------------- #
    # Held in a dict so the worker thread can mutate it without a `nonlocal`.
    tr_state = {"english": "", "busy": False}

    def translate_async(glosses):
        """Run the Claude call off the main loop so the video never freezes."""
        tr_state["busy"] = True
        tr_state["english"] = "translating..."
        try:
            tr_state["english"] = translator.translate(glosses)
        finally:
            tr_state["busy"] = False

    prev_vec = None
    prev_time = time.time()
    last_debug = 0.0

    print("Running. Sign a word, pause, sign the next. Press Q to quit.")
    while True:
        ret, frame = cap.read()
        if not ret:
            continue

        # Flip + extract exactly like data collection did, so the live feature
        # distribution matches the training distribution.
        frame = cv2.flip(frame, 1)
        results, feature_vector = extractor.process_frame(frame)
        window.append(feature_vector)

        motion = hand_motion(prev_vec, feature_vector)
        present = hands_present(feature_vector)
        prev_vec = feature_vector
        # "Resting" = hands basically still, or no hands in frame at all.
        resting = (motion < args.motion_thresh) or (not present)

        status = "..."
        cur_label, cur_conf = "", 0.0
        if len(window) == config.SEQUENCE_LENGTH:
            prob_hist.append(classify(model, window, device))
            avg = np.mean(prob_hist, axis=0)          # smoothed probabilities
            order = np.argsort(avg)[::-1]
            cur_label, cur_conf = labels[int(order[0])], float(avg[order[0]])

            # A frame counts as real signing only if the hands are present AND
            # actually moving. Resting frames (idle THERE/NAME bias, or the pause
            # between words) must never feed the word decision.
            active_now = present and (motion >= args.motion_thresh)

            # ---- State machine ------------------------------------------- #
            if state == "IDLE":
                # Re-arm only after the hands have genuinely settled: a run of
                # consecutive REST/idle frames. A single REST blip (common in the
                # pause of a repetitive sign like HERE) is not enough, so one sign
                # can't machine-gun the sentence.
                if cur_label == "REST" or not present:
                    idle_run += 1
                else:
                    idle_run = 0
                if not armed and idle_run >= args.arm_frames:
                    armed = True
                if active_now and armed:              # a new sign is starting
                    state = "ACTIVE"
                    prob_sum = avg.copy()             # accumulate smoothed probs
                    active_frames = 1
                    rest_run = 0
                    idle_run = 0
            else:  # ACTIVE
                if present:
                    # Average probabilities across the WHOLE gesture instead of
                    # trusting any single frame. A brief spike on a transition
                    # word (e.g. HOW flashing to 1.00 while you sign WANT) gets
                    # outvoted by the many frames that actually show WANT.
                    # Count every hand-visible frame, not just moving ones:
                    # pointing signs (I, YOU, HERE...) hold still after a quick
                    # raise, and those still frames are the clearest — motion
                    # only decides when the gesture has ENDED (rest_run below).
                    prob_sum += avg
                    active_frames += 1
                if active_now:
                    rest_run = 0
                else:
                    rest_run += 1

                # Gesture ends on a sustained rest or when the hands leave frame.
                if rest_run >= args.rest_frames or not present:
                    mean = prob_sum / max(active_frames, 1)
                    widx = int(np.argmax(mean))
                    wconf = float(mean[widx])
                    word = labels[widx]
                    # REST means "no real sign happened here" (hands drifting /
                    # settling) — recognize it, but never add it to the sentence.
                    if (word != "REST" and active_frames >= args.min_active
                            and wconf >= args.threshold):
                        sentence.append(word)
                        armed = False   # require a REST before the next word
                        print(f"  + {word}  ({wconf:.2f})   "
                              f"sentence: {' '.join(sentence)}")
                    elif args.debug and word == "REST":
                        print(f"  (skipped REST {wconf:.2f})")
                    # Whether or not we committed, this gesture is over.
                    state = "IDLE"
                    prob_hist.clear()

            status = f"{cur_label} ({cur_conf:.2f})"

            if args.debug and time.time() - last_debug > 0.25:
                top3 = "  ".join(f"{labels[j]} {avg[j]:.2f}" for j in order[:3])
                print(f"[{state}] motion={motion:.4f} rest={resting}  top3: {top3}")
                last_debug = time.time()

        # ---- Overlay ------------------------------------------------------ #
        display = extractor.draw_landmarks(frame, results)

        buffering = len(window) < config.SEQUENCE_LENGTH
        if buffering:
            head = f"buffering {len(window)}/{config.SEQUENCE_LENGTH}"
            head_color = (0, 200, 255)
        else:
            head = f"[{state}]  {status}"
            head_color = (0, 255, 0) if state == "ACTIVE" else (200, 200, 200)
        cv2.putText(display, head, (30, 55),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, head_color, 2)

        # The running gloss (raw recognized signs, in signing order).
        sent_text = " ".join(sentence) if sentence else "(sign to begin)"
        cv2.putText(display, "GLOSS:", (30, 105),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(display, sent_text, (30, 145),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 3)

        # The Claude translation into natural English.
        if translator is not None:
            cv2.putText(display, "ENGLISH:", (30, 195),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(display, tr_state["english"] or "(press T)", (30, 235),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 120), 3)

        keys = "SPACE/C: clear   BACKSPACE: undo   Q: quit"
        if translator is not None:
            keys = "T: translate   " + keys
        cv2.putText(display, keys, (30, display.shape[0] - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180, 180, 180), 1)

        curr_time = time.time()
        fps = 1 / (curr_time - prev_time) if curr_time != prev_time else 0
        prev_time = curr_time
        cv2.putText(display, f"FPS: {int(fps)}", (display.shape[1] - 150, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2)

        cv2.imshow("Sign Sentence", display)
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key in (ord(' '), ord('c')):
            sentence.clear()
            tr_state["english"] = ""
        elif key in (8, 127):  # BACKSPACE / DELETE
            if sentence:
                sentence.pop()
        elif key == ord('t') and translator is not None and not tr_state["busy"]:
            # Fire the Claude call on a daemon thread so the video keeps running.
            if sentence:
                threading.Thread(
                    target=translate_async, args=(list(sentence),), daemon=True
                ).start()

    cap.release()
    cv2.destroyAllWindows()
    extractor.close()
    print(f"\nFinal sentence: {' '.join(sentence)}")
    print("Sentence session ended.")


if __name__ == "__main__":
    main()
