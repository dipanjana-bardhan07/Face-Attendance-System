import cv2
import mediapipe as mp


face_mesh = mp.solutions.face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True
)


def check_blink(frame):

    rgb = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )

    result = face_mesh.process(rgb)


    if not result.multi_face_landmarks:
        return False


    face_landmarks = result.multi_face_landmarks[0]


    left_eye_top = face_landmarks.landmark[159].y
    left_eye_bottom = face_landmarks.landmark[145].y

    right_eye_top = face_landmarks.landmark[386].y
    right_eye_bottom = face_landmarks.landmark[374].y


    left_eye = abs(left_eye_top - left_eye_bottom)
    right_eye = abs(right_eye_top - right_eye_bottom)


    # eye closed = blink detected
    if left_eye < 0.02 and right_eye < 0.02:
        return True


    return False