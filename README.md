# Face Detection Pipeline

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Build Status](https://img.shields.io/github/actions/workflow/status/amitesh-maurya/face-detection-pipeline/python-app.yml?branch=main)](https://github.com/amitesh-maurya/face-detection-pipeline/actions)

Detects faces in an image with one of four detectors and returns bounding boxes as JSON. It can be used as a Python class, a small Flask API, or a Gradio demo.

- Detectors: OpenCV Haar cascade, MTCNN, dlib HOG, `face_recognition`
- Inputs: file path, URL, base64 string, webcam frame, numpy array
- Output: bounding boxes, confidence, landmarks (MTCNN only), optional annotated image

## Install

Python 3.11 or 3.12.

```bash
git clone https://github.com/amitesh-maurya/face-detection-pipeline.git
cd face-detection-pipeline
pip install -r requirements.txt
```

That is enough for the OpenCV detector. The other three need extra packages:

```bash
pip install -r requirements-detectors.txt
```

`dlib` compiles from source, so CMake and a C++ compiler must be installed first.

## Usage

```python
from face_detection_pipeline import FaceDetectionPipeline

pipeline = FaceDetectionPipeline(detector_type="opencv")

results = pipeline.process_image("test_image.jpg", input_type="file", save_output=True)
results = pipeline.process_image("https://example.com/photo.jpg", input_type="url")
results = pipeline.process_image(0, input_type="webcam")
```

`process_image` does not raise. On failure it returns `{"status": "error", "error": "..."}`.

Options:

```python
FaceDetectionPipeline(
    detector_type="mtcnn",       # opencv | mtcnn | dlib | face_recognition
    confidence_threshold=0.8,
    nms_threshold=0.4,
    target_size=(640, 480),
)
```

Only MTCNN reports a real confidence score. The other detectors return a fixed 0.9.

## REST API

```bash
python face_detection_pipeline.py
```

Listens on `http://127.0.0.1:5000`. Set `HOST` and `PORT` to change that. The built-in Flask server is for local use; put a WSGI server in front of it for anything else.

| Method | Path | Body |
|--------|------|------|
| POST | `/api/detect` | JSON with `image_url` or `image_base64` |
| POST | `/api/detect/upload` | multipart form, field `file` |
| GET | `/api/health` | |

```bash
curl -F "file=@test_image.jpg" http://127.0.0.1:5000/api/detect/upload
```

Limits: images up to 10 MB and 25 megapixels. `image_url` must be http(s) and resolve to a public address; private and loopback addresses are refused.

## Gradio UI

```bash
python gradio_ui.py
```

Opens at `http://127.0.0.1:7860`.

## Output

```json
{
  "status": "success",
  "timestamp": "2025-08-01T23:55:00",
  "face_count": 1,
  "faces": [
    {
      "face_id": "AmiteshFD_0_20250801_235500",
      "bounding_box": {"x": 100, "y": 80, "width": 60, "height": 60},
      "confidence": 0.9921,
      "detector_used": "mtcnn",
      "metadata": {"area": 3600, "aspect_ratio": 1.0, "center": [130, 110]}
    }
  ]
}
```

Box coordinates are relative to the image after it has been scaled to fit `target_size`, not the original.

## License

MIT. See [LICENSE](LICENSE).
