# config.py

import os

LABELS = [
    # Pronouns (3)
    "I", "YOU", "WE",

    # Greetings / social (4)
    "HELLO", "THANK-YOU", "PLEASE", "SORRY",

    # Question words (4)
    "WHAT", "WHERE", "WHO", "HOW",

    # Verbs (8)
    "WANT", "GO", "HELP", "EAT", "DRINK", "LIKE", "NAME", "LEARN",

    # Nouns (5)
    "WATER", "FOOD", "SCHOOL", "HOME", "FRIEND",

    # Location / direction (4)
    "HERE", "THERE", "UP", "DOWN",

    # Modifiers (3)
    "NOT", "GOOD", "BAD",

    # Non-sign / idle catch-all (1): hands resting, lowered, or drifting between
    # signs. Trained so idle/transition windows land here instead of being forced
    # onto a real sign (which is why THERE/NAME acted as catch-alls before).
    # predict_sentence.py recognizes this label and never adds it to the sentence.
    "REST"
]

LABEL_MAP = {label: idx for idx, label in enumerate(LABELS)}
INDEX_TO_LABEL = {idx: label for label, idx in LABEL_MAP.items()}

# --- Pipeline constants ---
SEQUENCE_LENGTH = 30        # frames per sign window (tune in Week 2 if needed)
FEATURE_VECTOR_SIZE = 258   # pose(132) + left_hand(63) + right_hand(63)
FRAME_RATE = 20              # target FPS during recording

# --- Paths ---
# Absolute paths anchored to the project root (parent of this build/ dir),
# so recordings always land in the same place regardless of the working dir.
_BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(_BASE, "data", "sequences")
CLIPS_DIR = os.path.join(_BASE, "data", "raw_clips")
MODEL_DIR = os.path.join(_BASE, "models")

# --- Training-related placeholders ---
SAMPLES_PER_SIGN = 50
TRAIN_SPLIT = 0.70
VAL_SPLIT = 0.15
TEST_SPLIT = 0.15