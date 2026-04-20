import cv2

cap = cv2.VideoCapture(r"C:\Users\My PC\Desktop\URE_2\sample-5s.mp4")

print("Video opened:", cap.isOpened())

while True:
    ret, frame = cap.read()
    if not ret:
        break

    cv2.imshow("Test Video", frame)

    if cv2.waitKey(25) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()