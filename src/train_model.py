import cv2
import os
import numpy as np
import json


dataset_path = "dataset"
model_path = "models/face_model.yml"
label_path = "database/labels.json"


faces = []
ids = []

label_map = {}

current_id = 0


for file in os.listdir(dataset_path):

    if file.endswith(".jpg"):

        name = file.split("_")[0]


        if name not in label_map:

            label_map[name] = current_id
            current_id += 1


        img = cv2.imread(
            os.path.join(dataset_path,file),
            cv2.IMREAD_GRAYSCALE
        )


        faces.append(img)

        ids.append(label_map[name])



ids = np.array(ids)



recognizer = cv2.face.LBPHFaceRecognizer_create()


recognizer.train(
    faces,
    ids
)


recognizer.save(
    model_path
)



# save labels

reverse_map = {
    str(v):k
    for k,v in label_map.items()
}


with open(label_path,"w") as f:
    json.dump(
        reverse_map,
        f,
        indent=4
    )


print("Training completed!")
print(reverse_map)