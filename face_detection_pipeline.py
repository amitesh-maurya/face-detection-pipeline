import base64
import ipaddress
import json
import logging
import os
import socket
from datetime import datetime
from io import BytesIO
from os import path, makedirs
from typing import List, Dict, Tuple, Union
from urllib.parse import urljoin, urlparse

import cv2
import numpy as np
import requests
from flask import Flask, request, jsonify
from PIL import Image

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

MAX_IMAGE_BYTES = 10 * 1024 * 1024
MAX_IMAGE_PIXELS = 25_000_000
MAX_REDIRECTS = 3


def _calculate_face_metrics(faces: List[Dict]) -> List[Dict]:
    for i, face in enumerate(faces):
        x, y, w, h = face['bbox']
        face['area'] = w * h
        face['aspect_ratio'] = w / h if h > 0 else 1.0
        face['center'] = [x + w // 2, y + h // 2]
        face['face_id'] = f"AmiteshFD_{i}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

    return faces


def _refine_bounding_boxes(faces: List[Dict]) -> List[Dict]:
    """Pad each box by 10% and keep its origin inside the image."""
    refined_faces = []

    for face in faces:
        x, y, w, h = face['bbox']
        x = max(0, x)
        y = max(0, y)

        pad_w = int(w * 0.1)
        pad_h = int(h * 0.1)

        refined_face = face.copy()
        refined_face['bbox'] = [
            max(0, x - pad_w),
            max(0, y - pad_h),
            w + 2 * pad_w,
            h + 2 * pad_h
        ]
        refined_faces.append(refined_face)

    return refined_faces


def _detect_face_recognition(image: np.ndarray) -> List[Dict]:
    import face_recognition

    rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    face_locations = face_recognition.face_locations(rgb_image, model="hog")

    detected_faces = []
    for (top, right, bottom, left) in face_locations:
        w, h = right - left, bottom - top
        detected_faces.append({
            'bbox': [int(left), int(top), int(w), int(h)],
            'confidence': 0.9,  # face_recognition doesn't provide confidence
            'landmarks': None,
            'detector': 'face_recognition'
        })

    return detected_faces


def _apply_gamma_correction(image: np.ndarray, gamma: float = 1.0) -> np.ndarray:
    inv_gamma = 1.0 / gamma
    table = np.array([((i / 255.0) ** inv_gamma) * 255 for i in np.arange(0, 256)]).astype("uint8")
    return cv2.LUT(image, table)


def _decode_image(data: bytes) -> np.ndarray:
    """Decode encoded image bytes into a BGR array."""
    image = Image.open(BytesIO(data))
    if image.width * image.height > MAX_IMAGE_PIXELS:
        raise ValueError("Image dimensions are too large")
    return cv2.cvtColor(np.array(image.convert("RGB")), cv2.COLOR_RGB2BGR)


def _check_public_url(image_url: str):
    """Reject URLs that are not http(s) or that resolve to a private/loopback address."""
    parsed = urlparse(image_url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ValueError("Only http and https image URLs are supported")

    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    for info in socket.getaddrinfo(parsed.hostname, port, proto=socket.IPPROTO_TCP):
        if not ipaddress.ip_address(info[4][0]).is_global:
            raise ValueError("Image URL must point to a public address")


def capture_from_webcam(camera_index: int = 0) -> np.ndarray:
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open camera {camera_index}")

    ret, frame = cap.read()
    cap.release()

    if not ret:
        raise RuntimeError("Could not capture frame from camera")

    logger.info(f"Captured frame from camera {camera_index}")
    return frame


def load_image_from_url(image_url: str) -> np.ndarray:
    # Redirects are followed by hand so every hop goes through the address check.
    for _ in range(MAX_REDIRECTS + 1):
        _check_public_url(image_url)
        response = requests.get(image_url, timeout=10, stream=True, allow_redirects=False)
        if not response.is_redirect:
            break
        image_url = urljoin(image_url, response.headers["Location"])
        response.close()
    else:
        raise ValueError("Too many redirects")

    with response:
        response.raise_for_status()
        data = response.raw.read(MAX_IMAGE_BYTES + 1, decode_content=True)

    if len(data) > MAX_IMAGE_BYTES:
        raise ValueError("Image is larger than the 10 MB limit")

    logger.info(f"Loaded image from URL: {image_url}")
    return _decode_image(data)


def load_image_from_base64(base64_string: str) -> np.ndarray:
    if base64_string.startswith('data:image'):
        base64_string = base64_string.split(',', 1)[1]

    if len(base64_string) > MAX_IMAGE_BYTES * 4 // 3 + 4:
        raise ValueError("Image is larger than the 10 MB limit")

    image = _decode_image(base64.b64decode(base64_string))
    logger.info("Loaded image from base64 string")
    return image


def load_image_from_file(image_path: str) -> np.ndarray:
    if not path.exists(image_path):
        raise FileNotFoundError(f"Image file not found: {image_path}")

    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"Could not load image from {image_path}")

    logger.info(f"Loaded image from file: {image_path}")
    return image


def draw_detections(image: np.ndarray, faces: List[Dict]) -> np.ndarray:
    """Return a copy of the image with boxes, scores and landmarks drawn on it."""
    try:
        result_image = image.copy()

        for face in faces:
            x, y, w, h = face['bbox']

            cv2.rectangle(result_image, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(result_image, f"{face['confidence']:.2f}", (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

            landmarks = face.get('landmarks')
            if isinstance(landmarks, dict):
                for px, py in landmarks.values():
                    cv2.circle(result_image, (int(px), int(py)), 2, (255, 0, 0), -1)

        logger.info(f"Drew detections for {len(faces)} faces")
        return result_image

    except Exception as e:
        logger.error(f"Error drawing detections: {e}")
        return image


def save_results_to_file(results: Dict, output_path: str):
    with open(output_path, 'w') as f:
        json.dump(results, f, indent=2)
    logger.info(f"Results saved to {output_path}")


class FaceDetectionPipeline:
    """
    Face detection in five steps: load the image, preprocess it, run the
    chosen detector, filter/refine the boxes, and format the result.
    """

    def __init__(self,
                 detector_type: str = "opencv",
                 confidence_threshold: float = 0.5,
                 nms_threshold: float = 0.4,
                 target_size: Tuple[int, int] = (640, 480)):
        """
        Args:
            detector_type: 'opencv', 'mtcnn', 'dlib' or 'face_recognition'
            confidence_threshold: Minimum confidence score for a detection
            nms_threshold: Non-maximum suppression threshold
            target_size: Images are scaled to fit this size before detection
        """
        self.detector_type = detector_type
        self.confidence_threshold = confidence_threshold
        self.nms_threshold = nms_threshold
        self.target_size = target_size

        # The optional detectors are imported here so the OpenCV one works
        # without dlib or TensorFlow installed.
        if detector_type == "opencv":
            haar_cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
            self.face_cascade = cv2.CascadeClassifier(haar_cascade_path)
        elif detector_type == "mtcnn":
            from mtcnn import MTCNN
            self.mtcnn_detector = MTCNN()
        elif detector_type == "dlib":
            import dlib
            self.dlib_detector = dlib.get_frontal_face_detector()
        elif detector_type == "face_recognition":
            import face_recognition  # noqa: F401
        else:
            raise ValueError(f"Unsupported detector type: {detector_type}")

        logger.info(f"{detector_type} detector initialized")

    def preprocess_image(self, image: np.ndarray) -> Dict[str, np.ndarray]:
        """Resize, convert to grayscale, equalize, blur and gamma-correct the image."""
        try:
            processed_image = self._resize_image(image)
            gray_image = cv2.cvtColor(processed_image, cv2.COLOR_BGR2GRAY)
            equalized_image = cv2.equalizeHist(gray_image)
            blurred_image = cv2.GaussianBlur(equalized_image, (3, 3), 0)
            gamma_corrected = _apply_gamma_correction(blurred_image, gamma=0.8)

            logger.info("Image preprocessing completed")

            return {
                'original': image.copy(),
                'processed': processed_image,
                'gray': gray_image,
                'equalized': equalized_image,
                'final': gamma_corrected
            }

        except Exception as e:
            logger.error(f"Error in preprocessing: {e}")
            raise

    def _resize_image(self, image: np.ndarray) -> np.ndarray:
        h, w = image.shape[:2]
        target_w, target_h = self.target_size
        scale = min(target_w / w, target_h / h)

        return cv2.resize(image, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)

    def detect_faces(self, image: np.ndarray) -> List[Dict]:
        """Run the configured detector. Boxes are relative to the resized image."""
        try:
            processed_images = self.preprocess_image(image)
            detection_image = processed_images['final']

            if self.detector_type == "opencv":
                faces = self._detect_opencv_haar(detection_image)
            elif self.detector_type == "mtcnn":
                faces = self._detect_mtcnn(processed_images['processed'])
            elif self.detector_type == "dlib":
                faces = self._detect_dlib(detection_image)
            else:
                faces = _detect_face_recognition(processed_images['processed'])

            logger.info(f"Detected {len(faces)} faces using {self.detector_type}")
            return faces

        except Exception as e:
            logger.error(f"Error in face detection: {e}")
            raise

    def _detect_opencv_haar(self, gray_image: np.ndarray) -> List[Dict]:
        faces = self.face_cascade.detectMultiScale(
            gray_image,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(30, 30),
            flags=cv2.CASCADE_SCALE_IMAGE
        )

        detected_faces = []
        for (x, y, w, h) in faces:
            detected_faces.append({
                'bbox': [int(x), int(y), int(w), int(h)],
                'confidence': 0.9,  # Haar cascade doesn't provide confidence
                'landmarks': None,
                'detector': 'opencv_haar'
            })

        return detected_faces

    def _detect_mtcnn(self, image: np.ndarray) -> List[Dict]:
        rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        results = self.mtcnn_detector.detect_faces(rgb_image)

        detected_faces = []
        for result in results:
            if result['confidence'] >= self.confidence_threshold:
                bbox = result['box']
                detected_faces.append({
                    'bbox': [int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])],
                    'confidence': float(result['confidence']),
                    'landmarks': result['keypoints'],
                    'detector': 'mtcnn'
                })

        return detected_faces

    def _detect_dlib(self, gray_image: np.ndarray) -> List[Dict]:
        faces = self.dlib_detector(gray_image, 1)

        detected_faces = []
        for face in faces:
            x, y, w, h = face.left(), face.top(), face.width(), face.height()
            detected_faces.append({
                'bbox': [int(x), int(y), int(w), int(h)],
                'confidence': 0.9,  # Dlib doesn't provide confidence scores
                'landmarks': None,
                'detector': 'dlib'
            })

        return detected_faces

    def post_process_detections(self, faces: List[Dict]) -> List[Dict]:
        """Filter by confidence, drop overlapping boxes, then pad and annotate the rest."""
        try:
            if not faces:
                return faces

            filtered_faces = self._filter_by_confidence(faces)
            nms_faces = self._apply_nms(filtered_faces)
            refined_faces = _refine_bounding_boxes(nms_faces)
            final_faces = _calculate_face_metrics(refined_faces)

            logger.info(f"Post-processing completed: {len(faces)} -> {len(final_faces)} faces")
            return final_faces

        except Exception as e:
            logger.error(f"Error in post-processing: {e}")
            raise

    def _filter_by_confidence(self, faces: List[Dict]) -> List[Dict]:
        return [face for face in faces if face['confidence'] >= self.confidence_threshold]

    def _apply_nms(self, faces: List[Dict]) -> List[Dict]:
        if len(faces) <= 1:
            return faces

        boxes = [face['bbox'] for face in faces]
        confidences = [face['confidence'] for face in faces]

        indices = cv2.dnn.NMSBoxes(
            boxes,
            confidences,
            self.confidence_threshold,
            self.nms_threshold
        )

        if len(indices) == 0:
            return []
        return [faces[i] for i in np.array(indices).flatten()]

    def format_detection_results(self, faces: List[Dict],
                                 include_landmarks: bool = True,
                                 include_metadata: bool = True) -> Dict:
        try:
            results = {
                'status': 'success',
                'timestamp': datetime.now().isoformat(),
                'face_count': len(faces),
                'faces': []
            }

            for face in faces:
                face_result = {
                    'face_id': face.get('face_id', 'unknown'),
                    'bounding_box': {
                        'x': face['bbox'][0],
                        'y': face['bbox'][1],
                        'width': face['bbox'][2],
                        'height': face['bbox'][3]
                    },
                    'confidence': round(face['confidence'], 4),
                    'detector_used': face.get('detector', self.detector_type)
                }

                if include_landmarks and face.get('landmarks'):
                    face_result['landmarks'] = face['landmarks']

                if include_metadata:
                    face_result['metadata'] = {
                        'area': face.get('area', 0),
                        'aspect_ratio': round(face.get('aspect_ratio', 1.0), 2),
                        'center': face.get('center', [0, 0])
                    }

                results['faces'].append(face_result)

            logger.info(f"Formatted results for {len(faces)} faces")
            return results

        except Exception as e:
            logger.error(f"Error formatting results: {e}")
            return {
                'status': 'error',
                'timestamp': datetime.now().isoformat(),
                'error': str(e),
                'face_count': 0,
                'faces': []
            }

    def process_image(self, input_source: Union[str, int, np.ndarray],
                      input_type: str = "file",
                      save_output: bool = False,
                      output_dir: str = "output") -> Dict:
        """
        Run the whole pipeline on one image.

        Args:
            input_source: File path, URL, base64 string, camera index or numpy array
            input_type: "file", "url", "base64", "array" or "webcam"
            save_output: Write the JSON result and an annotated image to output_dir
            output_dir: Directory for saved outputs

        Returns:
            Detection results. Failures come back as {'status': 'error', ...}
            instead of raising.
        """
        try:
            if input_type == "file":
                image = load_image_from_file(input_source)
            elif input_type == "url":
                image = load_image_from_url(input_source)
            elif input_type == "base64":
                image = load_image_from_base64(input_source)
            elif input_type == "array":
                image = input_source
            elif input_type == "webcam":
                image = capture_from_webcam(input_source if isinstance(input_source, int) else 0)
            else:
                raise ValueError(f"Unsupported input type: {input_type}")

            detected_faces = self.detect_faces(image)
            processed_faces = self.post_process_detections(detected_faces)
            results = self.format_detection_results(processed_faces)

            if save_output:
                makedirs(output_dir, exist_ok=True)

                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                json_path = path.join(output_dir, f"detection_results_{timestamp}.json")
                save_results_to_file(results, json_path)

                annotated_image = draw_detections(image, processed_faces)
                img_path = path.join(output_dir, f"annotated_image_{timestamp}.jpg")
                cv2.imwrite(img_path, annotated_image)

                results['output_files'] = {
                    'results_json': json_path,
                    'annotated_image': img_path
                }

            return results

        except Exception as e:
            logger.error(f"Error in face detection pipeline: {e}")
            return {
                'status': 'error',
                'timestamp': datetime.now().isoformat(),
                'error': str(e),
                'face_count': 0,
                'faces': []
            }


class FaceDetectionAPI:
    """Flask wrapper around a FaceDetectionPipeline."""

    def __init__(self, pipeline: FaceDetectionPipeline):
        self.app = Flask(__name__)
        # A 10 MB image is about 13.4 MB once base64-encoded in a JSON body.
        self.app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024
        self.pipeline = pipeline
        self._setup_routes()

    def _setup_routes(self):

        @self.app.route('/api/detect', methods=['POST'])
        def detect_faces():
            data = request.get_json(silent=True) or {}
            image_url = data.get('image_url')
            image_base64 = data.get('image_base64')

            if isinstance(image_url, str) and image_url:
                results = self.pipeline.process_image(image_url, input_type="url")
            elif isinstance(image_base64, str) and image_base64:
                results = self.pipeline.process_image(image_base64, input_type="base64")
            else:
                return jsonify({'error': 'No image data provided'}), 400

            return jsonify(results)

        @self.app.route('/api/detect/upload', methods=['POST'])
        def upload_and_detect():
            file = request.files.get('file')
            if file is None or file.filename == '':
                return jsonify({'error': 'No file provided'}), 400

            data = file.read(MAX_IMAGE_BYTES + 1)
            if len(data) > MAX_IMAGE_BYTES:
                return jsonify({'error': 'Image is larger than the 10 MB limit'}), 413

            try:
                image = _decode_image(data)
            except (OSError, ValueError):
                return jsonify({'error': 'File is not a supported image'}), 400

            return jsonify(self.pipeline.process_image(image, input_type="array"))

        @self.app.route('/api/health', methods=['GET'])
        def health_check():
            return jsonify({
                'status': 'healthy',
                'detector_type': self.pipeline.detector_type,
                'timestamp': datetime.now().isoformat()
            })

    def run(self, host='127.0.0.1', port=5000, debug=False):
        self.app.run(host=host, port=port, debug=debug)


def main():
    api = FaceDetectionAPI(FaceDetectionPipeline(detector_type="opencv"))
    api.run(host=os.environ.get("HOST", "127.0.0.1"), port=int(os.environ.get("PORT", "5000")))


if __name__ == "__main__":
    main()
