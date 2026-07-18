import cv2
import mediapipe as mp

# MediaPipe modules
mp_holistic = mp.solutions.holistic
mp_drawing = mp.solutions.drawing_utils

# Open webcam
cap = cv2.VideoCapture(0)

# Load Holistic model
with mp_holistic.Holistic(
    static_image_mode=False,
    model_complexity=1,
    smooth_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
) as holistic:

    while cap.isOpened():

        success, frame = cap.read()

        if not success:
            break

        # Flip for selfie view
        frame = cv2.flip(frame, 1)

        # Convert BGR → RGB
        image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Improve performance
        image.flags.writeable = False

        # Detect landmarks
        results = holistic.process(image)

        image.flags.writeable = True

        # RGB → BGR
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

        # ----------------------------
        # Draw Pose
        # ----------------------------
        if results.pose_landmarks:
            mp_drawing.draw_landmarks(
                image,
                results.pose_landmarks,
                mp_holistic.POSE_CONNECTIONS
            )

        # ----------------------------
        # Draw Left Hand
        # ----------------------------
        if results.left_hand_landmarks:
            mp_drawing.draw_landmarks(
                image,
                results.left_hand_landmarks,
                mp_holistic.HAND_CONNECTIONS
            )

        # ----------------------------
        # Draw Right Hand
        # ----------------------------
        if results.right_hand_landmarks:
            mp_drawing.draw_landmarks(
                image,
                results.right_hand_landmarks,
                mp_holistic.HAND_CONNECTIONS
            )

        # Print number of landmarks
        if results.pose_landmarks:
            print("Pose:", len(results.pose_landmarks.landmark))

        if results.left_hand_landmarks:
            print("Left Hand:", len(results.left_hand_landmarks.landmark))

        if results.right_hand_landmarks:
            print("Right Hand:", len(results.right_hand_landmarks.landmark))

        cv2.imshow("MediaPipe Holistic", image)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()