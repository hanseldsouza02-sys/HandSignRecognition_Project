import cv2
import mediapipe as mp
import time

mp_holistic = mp.solutions.holistic
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles

cap = cv2.VideoCapture(0)

# Check camera opened properly
if not cap.isOpened():
    print("Could not open webcam. Try changing VideoCapture(0) to VideoCapture(1).")
    exit()

# --- Warm up the camera so exposure/lighting settles ---
for _ in range(30):
    cap.read()
    time.sleep(0.03)

# --- Countdown so you have time to get your hands in frame ---
countdown_seconds = 3
start_time = time.time()

while True:
    ret, frame = cap.read()
    if not ret:
        continue

    elapsed = time.time() - start_time
    remaining = countdown_seconds - int(elapsed)

    if remaining <= 0:
        break

    display_frame = frame.copy()
    cv2.putText(
        display_frame, f"Get ready: {remaining}", (50, 80),
        cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 0), 3
    )
    cv2.imshow("Holistic - Single Frame Test", display_frame)
    cv2.waitKey(1)

# --- Capture the actual frame to run detection on ---
ret, frame = cap.read()
cap.release()

if not ret:
    print("Failed to capture frame from webcam")
else:
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    with mp_holistic.Holistic(static_image_mode=True) as holistic:
        results = holistic.process(frame_rgb)

    print("Pose landmarks detected:", results.pose_landmarks is not None)
    print("Left hand landmarks detected:", results.left_hand_landmarks is not None)
    print("Right hand landmarks detected:", results.right_hand_landmarks is not None)

    if results.pose_landmarks:
        print("Number of pose points:", len(results.pose_landmarks.landmark))
    if results.left_hand_landmarks:
        print("Number of left hand points:", len(results.left_hand_landmarks.landmark))
    if results.right_hand_landmarks:
        print("Number of right hand points:", len(results.right_hand_landmarks.landmark))

    annotated_frame = frame.copy()

    mp_drawing.draw_landmarks(
        annotated_frame, results.pose_landmarks, mp_holistic.POSE_CONNECTIONS,
        landmark_drawing_spec=mp_drawing_styles.get_default_pose_landmarks_style()
    )
    mp_drawing.draw_landmarks(
        annotated_frame, results.left_hand_landmarks, mp_holistic.HAND_CONNECTIONS
    )
    mp_drawing.draw_landmarks(
        annotated_frame, results.right_hand_landmarks, mp_holistic.HAND_CONNECTIONS
    )

    cv2.imshow("Holistic - Single Frame Test", annotated_frame)
    cv2.waitKey(0)
    cv2.destroyAllWindows()