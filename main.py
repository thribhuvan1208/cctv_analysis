import cv2
import mediapipe as mp

mp_pose = mp.solutions.pose
pose = mp_pose.Pose()

mp_draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture("cctv_sample.mp4")
print("Video opened:", cap.isOpened())

prev_y = None

def detect_activity(landmarks):
    global prev_y

    nose_y = landmarks[0].y
    activity = "Normal"

    if prev_y is not None:
        diff = prev_y - nose_y

        if abs(diff) > 0.05:
            activity = "Running"

        if diff < -0.1:
            activity = "Falling"

    prev_y = nose_y
    return activity


while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = pose.process(rgb)

    if result.pose_landmarks:
        mp_draw.draw_landmarks(frame, result.pose_landmarks, mp_pose.POSE_CONNECTIONS)

        activity = detect_activity(result.pose_landmarks.landmark)

        cv2.putText(frame, activity, (50, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

    cv2.imshow("CCTV Analysis", frame)

    if cv2.waitKey(25) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()