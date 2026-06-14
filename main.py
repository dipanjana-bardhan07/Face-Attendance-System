import cv2
import os
import pandas as pd
from datetime import datetime

from src.liveness import check_blink


# Face detector

face_detector = cv2.CascadeClassifier(
    cv2.data.haarcascades +
    "haarcascade_frontalface_default.xml"
)


# Load trained model

recognizer = cv2.face.LBPHFaceRecognizer_create()

recognizer.read(
    "models/face_model.yml"
)


names = {
    0: "dipanjana"
}



# Attendance

attendance_file = "database/attendance.csv"


if not os.path.exists(attendance_file):

    df = pd.DataFrame(
        columns=[
            "Name",
            "Date",
            "Time"
        ]
    )

    df.to_csv(
        attendance_file,
        index=False
    )



def mark_attendance(name):

    df = pd.read_csv(attendance_file)


    if name not in df["Name"].values:

        now = datetime.now()


        new_entry = {
            "Name": name,
            "Date": now.strftime("%d-%m-%Y"),
            "Time": now.strftime("%H:%M:%S")
        }


        df.loc[len(df)] = new_entry


        df.to_csv(
            attendance_file,
            index=False
        )


        print("Attendance marked:", name)




camera = cv2.VideoCapture(0)


blink_verified = False



while True:


    ret, frame = camera.read()


    if not ret:
        break



    gray = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2GRAY
    )



    faces = face_detector.detectMultiScale(
        gray,
        1.3,
        5
    )



    for (x,y,w,h) in faces:


        if not blink_verified:


            if check_blink(frame):

                blink_verified = True

                print("Blink verified")

            else:

                text = "Blink once"


                cv2.putText(
                    frame,
                    text,
                    (50,50),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0,255,0),
                    2
                )

                continue




        face = gray[y:y+h, x:x+w]


        id, confidence = recognizer.predict(face)



        if confidence < 70 and id in names:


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




    cv2.imshow(
        "Face Attendance System",
        frame
    )



    if cv2.waitKey(1) & 0xFF == ord("q"):

        break




camera.release()

cv2.destroyAllWindows()