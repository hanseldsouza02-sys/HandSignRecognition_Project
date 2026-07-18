import cv2
import mediapipe as mp
import time
import warnings

warnings.filterwarnings("ignore", category=DeprecationWarning)

mp_holistic = mp.solutions.holistic
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles

cap = cv2.VideoCapture(0)
# cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
# cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

if not cap.isOpened():
    print("Could not open webcam. Try changing VideoCapture(0) to VideoCapture(1).")
    exit()

# --- Warm up the camera ---
for _ in range(30):
    cap.read()
    time.sleep(0.03)

# --- FPS tracking ---
prev_time = time.time()

# Use dynamic (video) mode this time, not static_image_mode
with mp_holistic.Holistic(
    static_image_mode=False,
     model_complexity=0, 
    min_detection_confidence=0.59,
    min_tracking_confidence=0.59
) as holistic:

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to read frame from webcam")
            break

        # Flip horizontally for a mirror-like, natural view
        frame = cv2.flip(frame, 1)

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame_rgb.flags.writeable = False  # perf optimization
        results = holistic.process(frame_rgb)
        #swap left.right hand lable correctelly for the flip
        results.left_hand_landmarks, results.right_hand_landmarks =( results.right_hand_landmarks, results.left_hand_landmarks)
        frame_rgb.flags.writeable = True

        annotated_frame = frame.copy()

        # Draw pose
        mp_drawing.draw_landmarks(
            annotated_frame, results.pose_landmarks, mp_holistic.POSE_CONNECTIONS,
            landmark_drawing_spec=mp_drawing_styles.get_default_pose_landmarks_style()
        )
        # Draw left hand
        mp_drawing.draw_landmarks(
            annotated_frame, results.left_hand_landmarks, mp_holistic.HAND_CONNECTIONS
        )
        # Draw right hand
        mp_drawing.draw_landmarks(
            annotated_frame, results.right_hand_landmarks, mp_holistic.HAND_CONNECTIONS
        )

        # --- FPS counter ---
        curr_time = time.time()
        fps = 1 / (curr_time - prev_time) if curr_time != prev_time else 0
        prev_time = curr_time
        cv2.putText(
            annotated_frame, f"FPS: {int(fps)}", (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2
        )

        # --- Detection status on screen ---
        status_text = f"Pose: {results.pose_landmarks is not None} | " \
                       f"L-Hand: {results.left_hand_landmarks is not None} | " \
                       f"R-Hand: {results.right_hand_landmarks is not None}"
        cv2.putText(
            annotated_frame, status_text, (10, 60),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2
        )

        cv2.imshow("Holistic - Live Feed (press 'q' to quit)", annotated_frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()