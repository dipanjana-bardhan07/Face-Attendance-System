import cv2
import os

if not os.path.exists("faces"):
    os.makedirs("faces")

face_detector = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

camera = cv2.VideoCapture(0)

name = input("Enter your name: ")

count = 0

while True:
    ret, frame = camera.read()

    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_detector.detectMultiScale(
        gray,
        scaleFactor=1.3,
        minNeighbors=5
    )

    for (x, y, w, h) in faces:

        count += 1

        cv2.rectangle(
            frame,
            (x, y),
            (x+w, y+h),
            (255, 0, 0),
            2
        )

        cv2.imwrite(
            f"faces/{name}_{count}.jpg",
            gray[y:y+h, x:x+w]
        )

    cv2.imshow("Face Dataset Creator", frame)

    if count >= 30:
        break

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break


camera.release()
cv2.destroyAllWindows()

print("Dataset created successfully!")
