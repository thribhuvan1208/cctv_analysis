import cv2
import mediapipe as mp

# Load video (you will change file name here)
video_path = input("C:\Users\My PC\Desktop\URE_2\test.mp4.mp4")

cap = cv2.VideoCapture(video_path)

# Output file
out = cv2.VideoWriter(
    "output.mp4",
    cv2.VideoWriter_fourcc(*'mp4v'),
    20,
    (640, 480)
)

mp_pose = mp.solutions.pose
pose = mp_pose.Pose()

mp_face = mp.solutions.face_detection
face = mp_face.FaceDetection()

mp_draw = mp.solutions.drawing_utils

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


while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.resize(frame, (640, 480))

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Pose detection
    result = pose.process(rgb)

    if result.pose_landmarks:
        mp_draw.draw_landmarks(frame, result.pose_landmarks, mp_pose.POSE_CONNECTIONS)
        activity = detect_activity(result.pose_landmarks.landmark)

        cv2.putText(frame, activity, (50, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

    # Face blur
    face_result = face.process(rgb)

    if face_result.detections:
        for detection in face_result.detections:
            bbox = detection.location_data.relative_bounding_box

            h, w, _ = frame.shape
            x = int(bbox.xmin * w)
            y = int(bbox.ymin * h)
            w_box = int(bbox.width * w)
            h_box = int(bbox.height * h)

            face_region = frame[y:y+h_box, x:x+w_box]
            face_region = cv2.GaussianBlur(face_region, (51, 51), 0)
            frame[y:y+h_box, x:x+w_box] = face_region

    out.write(frame)

cap.release()
out.release()

print("✅ Processing done. Output saved as output.mp4")