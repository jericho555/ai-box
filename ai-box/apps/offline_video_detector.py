# Import necessary packages
import os
import cv2
import numpy as np
import random
import argparse
import tensorflow as tf
import torch
from ultralytics import YOLO
import asone
from asone import PoseEstimator
from PIL import ImageFont, ImageDraw, Image
from asone.utils.draw import plot_skeleton_kpts, plot_one_box_kpt, plot_one_box_kpt_style
from collections import deque


def main(args):
    """
    Main function to process video, detect poses, objects, and annotate output.

    Args:
        args (Namespace): Parsed command-line arguments.
    """
    video_path = args.video
    os.makedirs(args.output_path, exist_ok=True)

    # Initialize pose estimator
    try:
        estimator = PoseEstimator(
            asone.YOLOV7_W6_POSE,
            weights=args.weights,
            use_cuda=args.use_cuda
        )
    except Exception as e:
        raise ValueError(f"Error initializing pose estimator: {e}")

    # Initialize YOLOv8 object detector
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    try:
        human_detector = YOLO("yolov8n.pt")
        human_detector.model.to(device)
    except Exception as e:
        raise ValueError(f"Error loading YOLOv8 model: {e}")

    # Load custom YOLOv11 model
    try:
        custom_model = YOLO("weights/best.pt")
        custom_model.to(device)
    except Exception as e:
        raise ValueError(f"Error loading custom YOLOv11 model: {e}")

    # Load video and get properties
    try:
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Unable to open video file: {video_path}")
    except Exception as e:
        raise ValueError(f"Error loading video: {e}")

    width = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    height = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    FPS = cap.get(cv2.CAP_PROP_FPS)
    fw, fh = int(width), int(height)

    # Setup video writer if saving output
    if args.save:
        try:
            video_writer = cv2.VideoWriter(
                os.path.join(args.output_path, os.path.basename(video_path)),
                cv2.VideoWriter_fourcc(*"mp4v"),
                FPS,
                (fw, fh)
            )
        except Exception as e:
            raise ValueError(f"Error setting up video writer: {e}")

    # Load TensorFlow model for action detection
    try:
        tf_model = tf.keras.models.load_model('asone/shopliftingmodel.h5')
    except Exception as e:
        raise ValueError(f"Error loading TensorFlow model: {e}")

    # Prepare sequence buffer and labels
    sequence = deque(maxlen=30)
    pose_name = ''
    actions = np.array(['Shoplifting', 'Normal State'])



    # Process video frames
    while True:
        ret, img = cap.read()
        if not ret:
            break

        # Estimate poses
        with torch.no_grad():
            pose_output = estimator.estimate_image(img)

        # Append keypoints
        for idx in range(pose_output.shape[0]):
            kpts = pose_output[idx, 7:].T
            sequence.append(kpts.tolist())

        # Perform action recognition every 30 frames
        if len(sequence) == 30:
            result = tf_model.predict(np.expand_dims(list(sequence), axis=0))
            pose_name = actions[np.argmax(result)]

        # Detect humans with YOLOv8
        with torch.no_grad():
            results = human_detector.predict(img, verbose=False)[0]
            boxes = results.boxes.xyxy
            confidences = results.boxes.conf
            classes = results.boxes.cls

        # Detect custom objects with YOLOv11
        with torch.no_grad():
            custom_results = custom_model.predict(img, verbose=False)[0]
            custom_boxes = custom_results.boxes.xyxy
            custom_confidences = custom_results.boxes.conf
            custom_classes = custom_results.boxes.cls

        # Analyze each detected person
        for box, conf, cls in zip(boxes, confidences, classes):
            x1, y1, x2, y2 = map(int, box)
            class_name1 = human_detector.names[int(cls)]

            if class_name1.lower() == 'person':
                # Draw skeleton
                for idx in range(pose_output.shape[0]):
                    kpts = pose_output[idx, 7:].T
                    plot_skeleton_kpts(img, kpts, 3)

                # Analyze custom detection per person
                for box1, conf1, cls1 in zip(custom_boxes, custom_confidences, custom_classes):
                    class_name2 = custom_model.names[int(cls1)]

                    if (
                            pose_name.lower() == 'shoplifting'
                            and class_name2.lower() == 'suspicious'
                            and conf1 > 0.6
                    ):
                        bbox_color = (0, 0, 255)
                        plot_one_box_kpt_style(
                            [x1, y1, x2, y2],
                            img,
                            label=f"{class_name1}: {pose_name} Highly Suspicious",
                            color=bbox_color
                        )


                    elif (
                            pose_name.lower() == 'normal state'
                            and class_name2.lower() == 'safe'
                            and conf1 > 0.9
                    ):
                        bbox_color = (0, 255, 0)
                        plot_one_box_kpt_style(
                            [x1, y1, x2, y2],
                            img,
                            label=f"{class_name1}: {class_name2} {pose_name}",
                            color=bbox_color
                        )

                    elif (
                            pose_name.lower() == 'shoplifting'
                            and class_name2.lower() != 'suspicious'
                            and conf1 > 0.6
                    ):
                        bbox_color = (255, 165, 0)
                        plot_one_box_kpt_style(
                            [x1, y1, x2, y2],
                            img,
                            label=f"{class_name1}: {pose_name} Likable Suspicion",
                            color=bbox_color
                        )

        # Save frame if required
        if args.save:
            video_writer.write(img)

        # Show frame
        cv2.imshow('Pose and Object Detection', img)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # Release resources
    cap.release()
    if args.save:
        video_writer.release()
    cv2.destroyAllWindows()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("video", help="Path of video")
    parser.add_argument('--cpu', default=True, action='store_false', dest='use_cuda',
                        help='If provided the model will run on cpu otherwise it will run on gpu')
    parser.add_argument('-w', '--weights', default=None, help='Path of trained weights')
    parser.add_argument('-o', '--output_path', default='data/results', help='path of output file')
    parser.add_argument('--no_display', action='store_false', default=True, dest='display',
                        help='if provided video will not be displayed')
    parser.add_argument('--no_save', action='store_false', default=True, dest='save',
                        help='if provided video will not be saved')

    args = parser.parse_args()
    main(args)


