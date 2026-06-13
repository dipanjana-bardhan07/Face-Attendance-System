import cv2
import os
import pandas as pd
import numpy as  np
from datetime import datetime


# Load face detector
face_detector = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)


# Load known faces
faces_folder = "faces"

known_faces = []
names = []

for file in os.listdir(faces_folder):
    if file.endswith(".jpg"):
        img = cv2.imread(os.path.join(faces_folder, file), 0)
        known_faces.append(img)
        names.append(file.split("_")[0])


# Create recognizer
recognizer = cv2.face.LBPHFaceRecognizer_create()


# Prepare training data
face_ids = []

# Prepare training data
face_ids = np.array(range(len(known_faces)))

recognizer.train(known_faces, face_ids)

# Attendance file
if not os.path.exists("attendance.csv"):
    df = pd.DataFrame(columns=["Name", "Date", "Time"])
    df.to_csv("attendance.csv", index=False)


def mark_attendance(name):

    df = pd.read_csv("attendance.csv")

    if name not in df["Name"].values:

        now = datetime.now()

        new_entry = {
            "Name": name,
            "Date": now.strftime("%d-%m-%Y"),
            "Time": now.strftime("%H:%M:%S")
        }

        df.loc[len(df)] = new_entry
        df.to_csv("attendance.csv", index=False)



camera = cv2.VideoCapture(0)


while True:

    ret, frame = camera.read()

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)


    faces = face_detector.detectMultiScale(
        gray,
        1.3,
        5
    )


    for (x,y,w,h) in faces:

        face = gray[y:y+h, x:x+w]


        id, confidence = recognizer.predict(face)


        if confidence < 70:

            name = names[id]

            mark_attendance(name)

            text = name

        else:

            text = "Unknown"


        cv2.rectangle(
            frame,
            (x,y),
            (x+w,y+h),
            (255,0,0),
            2
        )

        cv2.putText(
            frame,
            text,
            (x,y-10),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0,255,0),
            2
        )


    cv2.imshow("Attendance System", frame)


    if cv2.waitKey(1) & 0xFF == ord("q"):
        break



camera.release()
cv2.destroyAllWindows()
