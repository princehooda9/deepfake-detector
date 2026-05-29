# Deepfake Detector

> Upload a video and detect whether it's a deepfake using MTCNN face detection, FaceNet embeddings, and multi-signal heuristic analysis — served via a FastAPI web app.

## How It Works

Each video frame is analyzed across four signals:

| Signal | Description |
|---|---|
| Face Similarity | FaceNet embeddings compared across frames via cosine similarity — unnatural consistency or sudden jumps flag suspicion |
| Blur Detection | Laplacian variance on the face crop — deepfakes often have unnaturally smooth skin |
| Edge Artifacts | Canny edge density — GAN-generated faces leave characteristic boundary artifacts |
| Noise Analysis | Pixel std dev — deepfake faces tend to have lower noise than real footage |

A **suspicious score** is accumulated per frame. If >30% of frames are flagged, the video is classified as **FAKE**.

## Demo

| Real Video | Fake Video |
|---|---|
| Score: 2.39% → REAL VIDEO | Score: 33.5% → FAKE VIDEO DETECTED |

## Tech Stack

[![Python](https://img.shields.io/badge/Python-3776AB?style=flat&logo=python&logoColor=white)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=flat&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat&logo=pytorch&logoColor=white)](https://pytorch.org)

`FastAPI` · `MTCNN` · `FaceNet (InceptionResnetV1)` · `OpenCV` · `PyTorch`

## Repository Structure

```
deepfake-detector/
├── main.py           # FastAPI app + upload/result routes
├── detector.py       # core detection logic
├── templates/
│   ├── index.html    # upload UI
│   └── result.html   # result display
├── static/
│   ├── uploads/      # input videos (gitignored)
│   └── outputs/      # annotated output videos (gitignored)
├── requirements.txt
└── README.md
```

## How to Run

```bash
git clone https://github.com/princehooda9/deepfake-detector
cd deepfake-detector
pip install -r requirements.txt
uvicorn main:app --reload
```

Then open http://localhost:8000, upload a video, and get the result.
