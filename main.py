import cv2
import mediapipe as mp
import numpy as np
import json
import time
from pathlib import Path
import keras

model_dir = Path(__file__).resolve().parent / "emotion_recognizer"

with (model_dir / "config.json").open() as f:
    model_config = json.load(f)

emotion_recognizer = keras.saving.deserialize_keras_object(model_config)
emotion_recognizer.load_weights(model_dir / "model.weights.h5")

BaseOptions = mp.tasks.BaseOptions
FaceLandmarker = mp.tasks.vision.FaceLandmarker
FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

emotion_labels = [
    "angry",
    "disgusted",
    "fearful",
    "happy",
    "neutral",
    "sad",
    "surprised",
]

# Check what input shape the model expects.
print("Model input shape:", emotion_recognizer.input_shape)
print("Model output shape:", emotion_recognizer.output_shape)

options = FaceLandmarkerOptions(
    base_options=BaseOptions(model_asset_path="face_landmarker.task"),
    running_mode=VisionRunningMode.VIDEO,
    num_faces=1,
    output_face_blendshapes=True,
)

cam = cv2.VideoCapture(0)
cam.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cam.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
if not cam.isOpened():
    raise RuntimeError("Camera could not be opened")

try:
    with FaceLandmarker.create_from_options(options) as landmarker:
        while True:
            ok, frame = cam.read()
            if not ok:
                break

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb,
            )
            result = landmarker.detect_for_video(
                mp_image,
                time.monotonic_ns() // 1_000_000,
            )

            if result.face_landmarks and result.face_blendshapes:
                height, width = frame.shape[:2]

                # Optional - uncomment to show each landmark as a green circle
                #for landmark in result.face_landmarks[0]:
                #    x = int(landmark.x * width)
                #    y = int(landmark.y * height)
                #    cv2.circle(frame, (x, y), 1, (0, 255, 0), -1)

                # Convert MediaPipe categories to a numeric feature vector.
                categories = result.face_blendshapes[0]
                features = np.array(
                    [category.score for category in categories],
                    dtype=np.float32,
                )

                # For a model with input shape (None, number_of_features):
                model_input = features.reshape(1, -1)
                probabilities = np.asarray(
                    emotion_recognizer(model_input, training=False)
                )[0]
                emotion_index = int(np.argmax(probabilities))
                emotion = emotion_labels[emotion_index]
                confidence = float(probabilities[emotion_index])

                cv2.putText(
                    frame,
                    f"Emotion: {emotion} ({confidence:.0%})",
                    (10, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.0,
                    (0, 0, 0),
                    2,
                )

            cv2.imshow("Henlo", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
finally:
    cam.release()
    cv2.destroyAllWindows()
