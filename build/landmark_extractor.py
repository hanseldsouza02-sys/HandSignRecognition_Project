"""
landmark_extractor.py

Extracts pose + hand landmarks from a video frame using MediaPipe Holistic,
normalizes them, and returns a fixed-size flattened feature vector.

Feature vector layout (per frame):
    Pose:        33 points x (x, y, z, visibility) = 132 values
    Left hand:   21 points x (x, y, z)              = 63 values
    Right hand:  21 points x (x, y, z)               = 63 values
    ------------------------------------------------------------
    Total: 258 values per frame
"""

import cv2
import numpy as np
import mediapipe as mp
import warnings

warnings.filterwarnings("ignore", category=DeprecationWarning)

mp_holistic = mp.solutions.holistic
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles


class LandmarkExtractor:
    def __init__(self, model_complexity=0, min_detection_confidence=0.5,
                 min_tracking_confidence=0.5, static_image_mode=False):
        self.holistic = mp_holistic.Holistic(
            static_image_mode=static_image_mode,
            model_complexity=model_complexity,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence
        )

    def process_frame(self, frame_bgr):
        """
        Runs Holistic on a single BGR frame (as read by OpenCV).
        Returns:
            results: raw MediaPipe results object (for drawing/debugging)
            feature_vector: flattened, normalized np.array of shape (258,)
        """
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        frame_rgb.flags.writeable = False
        results = self.holistic.process(frame_rgb)
        frame_rgb.flags.writeable = True

        # Fix MediaPipe's left/right hand swap issue (see earlier discussion)
        results.left_hand_landmarks, results.right_hand_landmarks = (
            results.right_hand_landmarks, results.left_hand_landmarks
        )

        feature_vector = self._extract_and_normalize(results)
        return results, feature_vector

    def _extract_and_normalize(self, results):
        pose = self._extract_pose(results.pose_landmarks)
        left_hand = self._extract_hand(results.left_hand_landmarks)
        right_hand = self._extract_hand(results.right_hand_landmarks)

        pose, left_hand, right_hand = self._normalize(pose, left_hand, right_hand)

        return np.concatenate([pose, left_hand, right_hand])

    def _extract_pose(self, pose_landmarks):
        if pose_landmarks is None:
            return np.zeros(33 * 4)  # x, y, z, visibility
        return np.array([
            [lm.x, lm.y, lm.z, lm.visibility]
            for lm in pose_landmarks.landmark
        ]).flatten()

    def _extract_hand(self, hand_landmarks):
        if hand_landmarks is None:
            return np.zeros(21 * 3)  # x, y, z
        return np.array([
            [lm.x, lm.y, lm.z]
            for lm in hand_landmarks.landmark
        ]).flatten()

    def _normalize(self, pose, left_hand, right_hand):
        """
        Normalizes coordinates relative to the shoulder midpoint (pose landmarks
        11 = left shoulder, 12 = right shoulder), so the feature vector is
        invariant to where you're standing in the frame.
        """
        pose_reshaped = pose.reshape(33, 4)

        left_shoulder = pose_reshaped[11, :3]
        right_shoulder = pose_reshaped[12, :3]

        # If pose wasn't detected, skip normalization (all zeros already)
        if np.all(left_shoulder == 0) and np.all(right_shoulder == 0):
            return pose, left_hand, right_hand

        center = (left_shoulder + right_shoulder) / 2.0
        # Use shoulder width as a scale reference so it's also distance-invariant
        scale = np.linalg.norm(left_shoulder - right_shoulder)
        scale = scale if scale > 1e-6 else 1.0

        # Normalize pose (x, y, z only; leave visibility untouched)
        pose_reshaped[:, :3] = (pose_reshaped[:, :3] - center) / scale
        pose = pose_reshaped.flatten()

        # Normalize hands the same way, relative to the same center/scale
        left_hand = self._normalize_hand(left_hand, center, scale)
        right_hand = self._normalize_hand(right_hand, center, scale)

        return pose, left_hand, right_hand

    def _normalize_hand(self, hand_flat, center, scale):
        if np.all(hand_flat == 0):
            return hand_flat
        hand_reshaped = hand_flat.reshape(21, 3)
        hand_reshaped = (hand_reshaped - center) / scale
        return hand_reshaped.flatten()

    def draw_landmarks(self, frame_bgr, results):
        """Draws pose + hand landmarks on a frame for visualization/debugging."""
        annotated = frame_bgr.copy()
        mp_drawing.draw_landmarks(
            annotated, results.pose_landmarks, mp_holistic.POSE_CONNECTIONS,
            landmark_drawing_spec=mp_drawing_styles.get_default_pose_landmarks_style()
        )
        mp_drawing.draw_landmarks(
            annotated, results.left_hand_landmarks, mp_holistic.HAND_CONNECTIONS
        )
        mp_drawing.draw_landmarks(
            annotated, results.right_hand_landmarks, mp_holistic.HAND_CONNECTIONS
        )
        return annotated

    def close(self):
        self.holistic.close()


# --- Quick test / demo when run directly ---
if __name__ == "__main__":
    import time

    cap = cv2.VideoCapture(0)
    # cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    # cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    if not cap.isOpened():
        print("Could not open webcam.")
        exit()

    for _ in range(30):
        cap.read()
        time.sleep(0.03)

    extractor = LandmarkExtractor(model_complexity=0)
    prev_time = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        results, feature_vector = extractor.process_frame(frame)

        annotated = extractor.draw_landmarks(frame, results)

        curr_time = time.time()
        fps = 1 / (curr_time - prev_time) if curr_time != prev_time else 0
        prev_time = curr_time

        cv2.putText(annotated, f"FPS: {int(fps)}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.putText(annotated, f"Feature vector shape: {feature_vector.shape}",
                    (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

        cv2.imshow("Landmark Extractor Test", annotated)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    print(feature_vector[:10])   # first few pose values
    print(feature_vector.min(), feature_vector.max())  # should be roughly small numbers, not huge or NaN
    print(np.isnan(feature_vector).any())  # should be False
    cap.release()
    cv2.destroyAllWindows()
    extractor.close()