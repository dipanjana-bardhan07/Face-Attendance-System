import cv2
import os


dataset_path = "dataset"


if not os.path.exists(dataset_path):
    os.makedirs(dataset_path)


face_detector = cv2.CascadeClassifier(
    cv2.data.haarcascades +
    "haarcascade_frontalface_default.xml"
)


name = input("Enter your name: ")

count = 0


camera = cv2.VideoCapture(0)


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

        count += 1


        cv2.imwrite(
            f"{dataset_path}/{name}_{count}.jpg",
            gray[y:y+h,x:x+w]
        )


        cv2.rectangle(
            frame,
            (x,y),
            (x+w,y+h),
            (255,0,0),
            2
        )


    cv2.putText(
        frame,
        f"Images: {count}/30",
        (20,40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0,255,0),
        2
    )


    cv2.imshow(
        "Register Face",
        frame
    )


    if count >= 30:
        break


    if cv2.waitKey(1) & 0xff == ord("q"):
        break


camera.release()
cv2.destroyAllWindows()


print("Registration completed!")