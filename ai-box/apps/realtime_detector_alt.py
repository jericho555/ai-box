import os
import argparse
import atexit
import importlib
import threading
import time
import uuid
from collections import deque
from datetime import datetime
import sys
from pathlib import Path

import cv2
import numpy as np
import tensorflow as tf
import torch
from ultralytics import YOLO
from .model_config_loader import load_model_config

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _import_symbol(module_name: str, symbol_name: str):
    module = importlib.import_module(module_name)
    return getattr(module, symbol_name)


GStreamerServer = _import_symbol("networking.gstreamer_server", "GStreamerServer")

try:
    asone = importlib.import_module("asone")
    PoseEstimator = getattr(asone, "PoseEstimator", None)
    asone_draw = importlib.import_module("asone.utils.draw")
    plot_skeleton_kpts = getattr(asone_draw, "plot_skeleton_kpts", None)
    plot_one_box_kpt = getattr(asone_draw, "plot_one_box_kpt", None)
except Exception:
    asone = None
    PoseEstimator = None
    plot_skeleton_kpts = None
    plot_one_box_kpt = None

try:
    import firebase_admin
    from firebase_admin import credentials, firestore, storage
except Exception:
    firebase_admin = None
    credentials = None
    firestore = None
    storage = None


_FIREBASE_KEY = os.getenv("FIREBASE_KEY", "secrets/smart-sbc-alert-firebase-adminsdk-fbsvc-f2e0c6544a.json")
_FIREBASE_BUCKET = os.getenv("FIREBASE_BUCKET", "smart-sbc-alert.firebasestorage.app")


def upload_to_firebase(local_path: str, bucket_name: str | None = None) -> None:
    """Upload a local file to Firebase Storage under incidents/<device_id>/."""
    if storage is None or bucket is None:
        print(f"[WARN] Firebase storage unavailable, skipping upload for: {local_path}")
        return
    try:
        _bucket = storage.bucket(bucket_name) if bucket_name else bucket
        blob = _bucket.blob(f"incidents/{os.path.basename(local_path)}")
        blob.upload_from_filename(local_path)
        print(f"[INFO] Uploaded {local_path} → {blob.name}")
    except Exception as exc:
        print(f"[WARN] Firebase upload failed for {local_path}: {exc}")


db = None
bucket = None
if firebase_admin is not None and credentials is not None and firestore is not None and storage is not None:
    try:
        if not firebase_admin._apps:
            cred = credentials.Certificate(_FIREBASE_KEY)
            firebase_admin.initialize_app(cred, {
                "storageBucket": _FIREBASE_BUCKET,
            })
        db = firestore.client()
        bucket = storage.bucket()
    except Exception as exc:
        print(f"[WARN] Firebase init failed, continuing without cloud upload: {exc}")

# Device Settings
class DeviceSettings:
    def __init__(self, device_id):
        self.device_id = device_id
        self.settings = {}
        self.ready_event = threading.Event()
        self._start_listener()

    def _start_listener(self):
        if db is None:
            print("[WARN] Firestore unavailable; remote device settings listener disabled.")
            return
        # Query the 'device' collection for a document with field 'deviceId' equal to self.device_id
        device_query = db.collection("device").where("deviceId", "==", self.device_id).limit(1)
        docs = device_query.get()

        if not docs:
            print(f"❌ No device found with deviceId: {self.device_id}")
            return

        device_doc_ref = docs[0].reference
        config_doc_ref = device_doc_ref.collection("settings").document("config")

        config_doc_ref.on_snapshot(self._on_snapshot)
        print(f"📡 Listening for device settings for deviceId: {self.device_id}")

    def _on_snapshot(self, doc_snapshot, changes, read_time):
        for doc in doc_snapshot:
            data = doc.to_dict()
            print("📄 Snapshot received:", data)
            if data:
                self.settings = data
                self.ready_event.set()
                print("✅ Settings updated:", self.settings)
            else:
                print("⚠️ Config document is empty or missing.")

    def get(self, key, default=None):
        return self.settings.get(key, default)

    def all(self):
        return self.settings



# Instantiate once and reuse
device_settings = DeviceSettings("device001")  # 🔁 Replace with real device ID

# Constants
BUFFER_SECONDS = 5  # Number of seconds to record before and after an incident
FRAME_RATE = 30  # Frame rate of the webcam
BUFFER_SIZE = BUFFER_SECONDS * FRAME_RATE  # Size of the frame buffer

# Initialize frame buffer
frame_buffer = deque(maxlen=BUFFER_SIZE)


def _draw_skeleton(image: np.ndarray, kpts: np.ndarray) -> None:
    draw_fn = plot_skeleton_kpts
    if draw_fn is not None and callable(draw_fn):
        try:
            draw_fn(image, kpts, 3)
        except Exception as e:
            print(f"[WARN] Skeleton draw failed: {e}")
    else:
        print("[WARN] plot_skeleton_kpts is not available or not callable.")


def _draw_box(image: np.ndarray, bbox: list[int], label: str, color: list[int]) -> None:
    draw_fn = plot_one_box_kpt
    if draw_fn is not None and callable(draw_fn):
        try:
            draw_fn(bbox, image, label=label, color=color)
        except Exception as e:
            print(f"[WARN] Box draw failed: {e}")
        return
    if bbox is not None and len(bbox) == 4:
        x1, y1, x2, y2 = [int(v) for v in bbox]
        try:
            if all(hasattr(cv2, attr) for attr in ['rectangle', 'putText', 'FONT_HERSHEY_SIMPLEX']):
                cv2.rectangle(image, (x1, y1), (x2, y2), tuple(int(v) for v in color), 2)
                cv2.putText(image, label, (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, tuple(int(v) for v in color), 2)
            else:
                print("[WARN] OpenCV drawing functions not available.")
        except Exception as e:
            print(f"[WARN] OpenCV box/label draw failed: {e}")
    else:
        print("[WARN] Invalid bbox provided to _draw_box.")



def main(args):
    """
    Main function to process video, detect poses, objects, and annotate output.

    Args:
        args (Namespace): Parsed command-line arguments.
    """
    os.makedirs(args.output_path, exist_ok=True)

    pose_estimator_cls = PoseEstimator
    asone_module = asone
    if pose_estimator_cls is None or asone_module is None or not callable(pose_estimator_cls):
        raise RuntimeError("asone pose runtime is not available or not callable; install project dependencies and retry")

    # Initialize pose estimator
    try:
        pose_flag = getattr(asone_module, "YOLOV7_W6_POSE", None)
        if pose_flag is None:
            raise ValueError("YOLOV7_W6_POSE not found in asone module.")
        if not callable(pose_estimator_cls):
            raise ValueError("PoseEstimator is not callable.")
        estimator = pose_estimator_cls(pose_flag, weights=args.weights, use_cuda=args.use_cuda)
    except Exception as e:
        raise ValueError(f"Error initializing pose estimator: {e}")

    # Initialize YOLOv8 object detector
    device = 'cuda' if torch.cuda.is_available() and args.use_cuda else 'cpu'
    try:
        human_detector = YOLO("yolov8n.pt")  # Use 'yolov8n.pt' or another YOLOv8 model
        human_detector.model.to(device)
    except Exception as e:
        raise ValueError(f"Error loading YOLOv8 model: {e}")

    # Load custom YOLOv11 model
    try:
        custom_model = YOLO("weights/best.pt")  # Replace with the path to your custom YOLOv11 model
        custom_model.to(device)
    except Exception as e:
        raise ValueError(f"Error loading custom YOLOv11 model: {e}")

    # Load TensorFlow model for action detection
    try:
        tf_model = tf.keras.models.load_model('asone/shopliftingmodel.h5')
    except Exception as e:
        raise ValueError(f"Error loading TensorFlow model: {e}")

    # Load model config for class labels
    model_config = load_model_config()
    object_labels = model_config.get('object_detector', {}).get('allowed_labels', ["normal", "suspicious"])
    action_labels = model_config.get('action_classifier', {}).get('class_labels', ["normal", "shoplifting"])

    # Initialize GStreamer receiver (bind comes from --server-ip / host:port)
    receiver = GStreamerServer(bind_address=f"udp://0.0.0.0:{args.gst_port}")

    # Initialize video writer
    writer = None
    (H, W) = (None, None)
    start_time = None  # Track the start time of the incident recording
    output_file = None  # Path to the output video file

    def safe_create_videowriter(filename, frame_rate, size):
        if not (hasattr(cv2, 'VideoWriter') and hasattr(cv2, 'VideoWriter_fourcc')):
            print("[WARN] OpenCV VideoWriter or VideoWriter_fourcc not available.")
            return None
        try:
            fourcc = cv2.VideoWriter_fourcc(*"mp4v") if hasattr(cv2, 'VideoWriter_fourcc') else 0
            return cv2.VideoWriter(filename, fourcc, frame_rate, size) if hasattr(cv2, 'VideoWriter') else None
        except Exception as e:
            print(f"[WARN] Failed to create VideoWriter: {e}")
            return None

    # Function to clean up temporary files
    def cleanup():
        try:
            if output_file and os.path.exists(output_file):
                os.remove(output_file)
                print(f"[INFO] Deleted temporary file: {output_file}")
        except Exception as e:
            print(f"[WARN] Cleanup failed: {e}")

    # Register cleanup function to run on program exit
    atexit.register(cleanup)

    # Use deque for efficient sequence management
    sequence = deque(maxlen=30)  # Stores the last 30 frames of keypoints
    pose_name = action_labels[0] if action_labels else ''
    actions = np.array(action_labels)

    # Loop through video frames
    while True:
        # Receive frame and sender name
        packet = receiver.recv()
        if packet is None:
            time.sleep(0.01)
            continue
        sender_name, img = packet

        # Resize the frame
        try:
            if hasattr(cv2, 'resize'):
                img = cv2.resize(img, (640, 480))
            else:
                print("[WARN] OpenCV resize not available; skipping resize.")
        except Exception as e:
            print(f"[WARN] OpenCV resize failed: {e}")

        # Update frame dimensions
        if W is None or H is None:
            (H, W) = img.shape[:2]

        # Add the frame to the buffer
        frame_buffer.append(img)

        # Estimate poses
        with torch.no_grad():  # Reduce memory usage during inference
            pose_output = estimator.estimate_image(img)

        if pose_output is None:
            pose_output = np.empty((0, 0), dtype=np.float32)

        # Collect keypoints for action recognition
        for idx in range(pose_output.shape[0]):
            kpts = pose_output[idx, 7:].T
            sequence.append(kpts.tolist())  # Add keypoints to sequence

        # Perform action recognition every 30 frames
        if len(sequence) == 30:
            try:
                result = tf_model.predict(np.expand_dims(list(sequence), axis=0))
                pose_name = actions[np.argmax(result)]
            except Exception as e:
                print(f"[WARN] Action recognition failed: {e}")
                pose_name = actions[0] if len(actions) > 0 else ''

        # Human detection using YOLOv8
        with torch.no_grad():  # Reduce memory usage during inference
            results = human_detector.predict(img, verbose=False)[0]  # Run YOLOv8 detection
            boxes = results.boxes.xyxy  # Bounding box coordinates
            confidences = results.boxes.conf  # Confidence scores
            classes = results.boxes.cls  # Class IDs

        # Run custom YOLOv11 model inference
        with torch.no_grad():  # Reduce memory usage during inference
            custom_results = custom_model.predict(img, verbose=False)[0]
            custom_boxes = custom_results.boxes.xyxy  # Bounding box coordinates
            custom_confidences = custom_results.boxes.conf  # Confidence scores
            custom_classes = custom_results.boxes.cls  # Class IDs

        # Draw bounding boxes for detected objects and analyze poses
        for box, conf, cls in zip(boxes, confidences, classes):
            x1, y1, x2, y2 = map(int, box)  # Extract bounding box coordinates
            class_name1 = human_detector.names[int(cls)]  # Get class name from ID

            # Check if the detected object is a person
            if class_name1.lower() == 'person':
                # Draw skeleton for the person
                for idx in range(pose_output.shape[0]):
                    kpts = pose_output[idx, 7:].T  # Extract keypoints
                    _draw_skeleton(img, kpts)

                # Check custom detector results for suspicious objects
                for box1, conf1, cls1 in zip(custom_boxes, custom_confidences, custom_classes):
                    # Use config-driven object label
                    if int(cls1) < len(object_labels):
                        class_name2 = object_labels[int(cls1)]
                    else:
                        class_name2 = custom_model.names[int(cls1)] if hasattr(custom_model, 'names') else str(cls1)

                    # Determine the bounding box color based on pose state and object detection
                    is_suspicious_pose = pose_name.lower() == action_labels[1].lower() if len(action_labels) > 1 else False
                    is_suspicious_object = class_name2.lower() == object_labels[1].lower() if len(object_labels) > 1 else False
                    if is_suspicious_pose and is_suspicious_object and conf1 > 0.6:
                        bbox_color = [0, 0, 255]  # Red for shoplifting
                        _draw_box(
                            image=img,
                            bbox=[x1, y1, x2, y2],
                            label=f"{class_name1}: {pose_name} --Highly Suspicious",
                            color=bbox_color,
                        )

                        # Initialize video writer if not already initialized
                        if writer is None and args.save:
                            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                            unique_id = str(uuid.uuid4())[:8]
                            output_file = os.path.join(args.output_path, f"incident_{timestamp}_{unique_id}.mp4")
                            writer = safe_create_videowriter(output_file, FRAME_RATE, (W, H))
                            for buffered_frame in frame_buffer:
                                writer.write(buffered_frame)
                            start_time = time.time()
                        if writer is not None:
                            writer.write(img)
                    elif is_suspicious_pose and not is_suspicious_object and conf1 > 0.6:
                        bbox_color = [255, 165, 0]  # Orange for suspicious pose only
                        _draw_box(
                            image=img,
                            bbox=[x1, y1, x2, y2],
                            label=f"{class_name1}: {pose_name} --Likable Suspicion",
                            color=bbox_color,
                        )
                        if writer is None and args.save:
                            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                            unique_id = str(uuid.uuid4())[:8]
                            output_file = os.path.join(args.output_path, f"incident_{timestamp}_{unique_id}.mp4")
                            writer = safe_create_videowriter(output_file, FRAME_RATE, (W, H))
                            for buffered_frame in frame_buffer:
                                writer.write(buffered_frame)
                            start_time = time.time()
                        if writer is not None:
                            writer.write(img)

        # If writer is active, check if we need to stop recording
        if writer is not None:
            # Record for 5 seconds after the incident
            if start_time is not None and (time.time() - start_time) >= BUFFER_SECONDS:
                writer.release()
                writer = None

                # Upload the video to Firebase Storage
                if args.save:
                    upload_to_firebase(output_file, args.bucket)
                    print(f"[INFO] Incident video saved and uploaded to Firebase Storage: {output_file}")

        # Display the frame
        if args.display:
            try:
                if hasattr(cv2, 'imshow') and hasattr(cv2, 'waitKey'):
                    cv2.imshow(f'Camera: {sender_name}', img)
                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        break
                else:
                    print("[WARN] OpenCV imshow/waitKey not available.")
            except Exception as e:
                print(f"[WARN] OpenCV display failed: {e}")

    # Release resources
    if writer is not None:
        writer.release()
    receiver.close()
    try:
        if hasattr(cv2, 'destroyAllWindows'):
            cv2.destroyAllWindows()
        else:
            print("[WARN] OpenCV destroyAllWindows not available.")
    except Exception as e:
        print(f"[WARN] OpenCV destroyAllWindows failed: {e}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("-n", "--num-cameras", type=int, default=5, help="Maximum number of cameras to process")
    parser.add_argument("-s", "--server-ip", required=True, help="IP address of the server to send frames")
    parser.add_argument("--gst-port", type=int, default=5555, help="UDP port to bind the GStreamer receiver")
    parser.add_argument('--cpu', default=True, action='store_false', dest='use_cuda',
                        help='If provided the model will run on cpu otherwise it will run on gpu')
    parser.add_argument('-w', '--weights', default=None, help='Path of trained weights')
    parser.add_argument('-o', '--output_path', default='data/results', help='Path of output file')
    parser.add_argument('--no_display', action='store_false', default=True, dest='display',
                        help='If provided video will not be displayed')
    parser.add_argument('--no_save', action='store_false', default=True, dest='save',
                        help='If provided video will not be saved')
    parser.add_argument('--bucket', default='your-firebase-storage-bucket.appspot.com', help='Firebase Storage bucket name')

    args = parser.parse_args()
    # server-ip is retained for backward compatibility; receiver binds locally using --gst-port.
    _ = args.server_ip
    main(args)
