import cv2
import numpy as np
import torch

from facenet_pytorch import MTCNN, InceptionResnetV1
from torchvision.transforms import functional as F


device = 'cpu'


mtcnn = MTCNN(device=device)

facenet_model = InceptionResnetV1(
    pretrained=None
).eval().to(device)



def cosine_similarity(a, b):

    return np.dot(a, b) / (
        np.linalg.norm(a) * np.linalg.norm(b)
    )



def detect_deepfake(video_path, output_path):

    cap = cv2.VideoCapture(video_path)

    fps = int(cap.get(cv2.CAP_PROP_FPS))

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))

    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')

    out = cv2.VideoWriter(
        output_path,
        fourcc,
        fps,
        (width, height)
    )

    previous_embedding = None

    frame_count = 0

    fake_frames = 0

    similarity_threshold = 0.97

    while True:

        ret, frame = cap.read()

        if not ret:
            break

        # SPEED BOOST
        if frame_count % 3 != 0:
            frame_count += 1
            continue

        rgb_frame = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        boxes, _ = mtcnn.detect(rgb_frame)

        if boxes is not None:

            x1, y1, x2, y2 = boxes[0].astype(int)

            x1 = max(0, x1)
            y1 = max(0, y1)

            face = rgb_frame[y1:y2, x1:x2]

            if face.size != 0:

                face = cv2.resize(face, (160, 160))

                face_tensor = F.to_tensor(face)\
                    .unsqueeze(0)\
                    .to(device)

                embedding = facenet_model(face_tensor)

                embedding = embedding.detach()\
                    .numpy()\
                    .flatten()

                suspicious_score = 0

                # -----------------------------
                # 1. FACE SIMILARITY
                # -----------------------------
                if previous_embedding is not None:

                    similarity = cosine_similarity(
                        embedding,
                        previous_embedding
                    )

                    if similarity < similarity_threshold:
                        suspicious_score += 1

                    if similarity > 0.999:
                        suspicious_score += 1

                previous_embedding = embedding

                # -----------------------------
                # 2. BLUR DETECTION
                # -----------------------------
                gray = cv2.cvtColor(
                    face,
                    cv2.COLOR_RGB2GRAY
                )

                blur_score = cv2.Laplacian(
                    gray,
                    cv2.CV_64F
                ).var()

                if blur_score < 80:
                    suspicious_score += 1

                # -----------------------------
                # 3. EDGE ARTIFACT DETECTION
                # -----------------------------
                edges = cv2.Canny(
                    gray,
                    100,
                    200
                )

                edge_density = np.mean(edges)

                if edge_density > 25:
                    suspicious_score += 1

                # -----------------------------
                # 4. NOISE DETECTION
                # -----------------------------
                noise = np.std(gray)

                if noise < 30:
                    suspicious_score += 1

                print("Blur:", blur_score)
                print("Noise:", noise)
                print("Edge Density:", edge_density)
                print("Suspicious Score:", suspicious_score)
                print("----------------------")

                # -----------------------------
                # FINAL DECISION
                # -----------------------------
                if suspicious_score >= 1:

                    fake_frames += 1

                    color = (0, 0, 255)

                    label = "FAKE"

                else:

                    color = (0, 255, 0)

                    label = "REAL"

                cv2.rectangle(
                    frame,
                    (x1, y1),
                    (x2, y2),
                    color,
                    2
                )

                cv2.putText(
                    frame,
                    f"{label} Score:{suspicious_score}",
                    (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    color,
                    2
                )

        frame_count += 1

        out.write(frame)

    cap.release()

    out.release()

    if frame_count == 0:
        return 0

    deepfake_percentage = (
        fake_frames / frame_count
    ) * 100

    if deepfake_percentage > 100:
        deepfake_percentage = 100

    return round(deepfake_percentage, 2)