# import necessary packages
import os
import cv2
import numpy as np
import random
import argparse
import tensorflow
import asone
from asone import PoseEstimator
from PIL import ImageFont, ImageDraw, Image
from .utils.draw import plot_skeleton_kpts
import yaml


def plot_one_box_kpt(x, im, color=None, label=None, line_thickness=3, font_scale=0.55):
    """
    Plots one bounding box on the image along with optional label and keypoints.

    Args:
        x (list): Coordinates for the bounding box [x1, y1, x2, y2].
        im (ndarray): Image on which to draw.
        color (list): RGB color for the bounding box.
        label (str): Optional text label.
        line_thickness (int): Thickness of the bounding box lines.
        font_scale (float): Font scale for the label text.
    """
    assert im.data.contiguous, 'Image must be contiguous. Use np.ascontiguousarray(im).'
    tl = line_thickness or round(0.002 * (im.shape[0] + im.shape[1]) / 2) + 1  # Auto-scaled line thickness
    color = color or (0, 255, 0)  # Use green as default for neatness
    c1, c2 = (int(x[0]), int(x[1])), (int(x[2]), int(x[3]))
    cv2.rectangle(im, c1, c2, color, thickness=tl, lineType=cv2.LINE_AA)  # Draw bounding box

    if label:
        # Add semi-transparent label background
        tf = max(tl - 1, 1)  # Font thickness
        t_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, tf)
        label_bg_tl = c1[0], c1[1] - t_size[1] - 8
        label_bg_br = c1[0] + t_size[0] + 8, c1[1]
        overlay = im.copy()
        cv2.rectangle(overlay, label_bg_tl, label_bg_br, color, -1, cv2.LINE_AA)
        alpha = 0.5  # Transparency factor
        cv2.addWeighted(overlay, alpha, im, 1 - alpha, 0, im)
        # Draw label text
        cv2.putText(im, label, (c1[0] + 4, c1[1] - 4), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), tf, cv2.LINE_AA)


def plot_skeleton_kpts(im, kpts, steps):
    # Plot the skeleton and keypoints for COCO dataset
    # Color palette for keypoints and skeleton
    palette = np.array([[255, 128, 0], [255, 153, 51], [255, 178, 102],
                        [230, 230, 0], [255, 153, 255], [153, 204, 255],
                        [255, 102, 255], [255, 51, 255], [102, 178, 255],
                        [51, 153, 255], [255, 153, 153], [255, 102, 102],
                        [255, 51, 51], [153, 255, 153], [102, 255, 102],
                        [51, 255, 51], [0, 255, 0], [0, 0, 255], [255, 0, 0],
                        [255, 255, 255]])
    # Skeleton connections based on COCO format
    skeleton = [[16, 14], [14, 12], [17, 15], [15, 13], [12, 13], [6, 12],
                [7, 13], [6, 7], [6, 8], [7, 9], [8, 10], [9, 11], [2, 3],
                [1, 2], [1, 3], [2, 4], [3, 5], [4, 6], [5, 7]]
    # Colors for skeleton lines
    pose_limb_color = palette[[9, 9, 9, 9, 7, 7, 7, 0, 0, 0, 0, 0, 16, 16, 16, 16, 16, 16, 16]]
    # Colors for keypoints
    pose_kpt_color = palette[[16, 16, 16, 16, 16, 0, 0, 0, 0, 0, 0, 9, 9, 9, 9, 9, 9]]
    radius_outer = 10  # Outer stroke radius
    thickness_outer = 4  # Thickness of the white stroke
    radius_inner = 6  # Inner circle radius
    num_kpts = len(kpts) // steps

    # Draw keypoints with a white stroke and filled inner circle
    for kid in range(num_kpts):
        r, g, b = pose_kpt_color[kid]
        x_coord, y_coord = kpts[steps * kid], kpts[steps * kid + 1]
        if not (x_coord % 640 == 0 or y_coord % 640 == 0):
            if steps == 3:
                conf = kpts[steps * kid + 2]
                if conf < 0.5:
                    continue  # Skip low-confidence keypoints

            # Outer circle (white stroke)
            cv2.circle(im, (int(x_coord), int(y_coord)), radius_outer, (255, 255, 255), thickness_outer)
            # Inner circle (filled)
            cv2.circle(im, (int(x_coord), int(y_coord)), radius_inner, (int(r), int(g), int(b)), -1)

    # Draw skeleton connections
    for sk_id, sk in enumerate(skeleton):
        r, g, b = pose_limb_color[sk_id]
        pos1 = (int(kpts[(sk[0] - 1) * steps]), int(kpts[(sk[0] - 1) * steps + 1]))
        pos2 = (int(kpts[(sk[1] - 1) * steps]), int(kpts[(sk[1] - 1) * steps + 1]))
        if steps == 3:
            conf1 = kpts[(sk[0] - 1) * steps + 2]
            conf2 = kpts[(sk[1] - 1) * steps + 2]
            if conf1 < 0.5 or conf2 < 0.5:
                continue
        if pos1[0] % 640 == 0 or pos1[1] % 640 == 0 or pos1[0] < 0 or pos1[1] < 0:
            continue
        if pos2[0] % 640 == 0 or pos2[1] % 640 == 0 or pos2[0] < 0 or pos2[1] < 0:
            continue
        # Skeleton line
        cv2.line(im, pos1, pos2, (int(r), int(g), int(b)), thickness=5)


def draw_Ui(img, x1, y1, x2, y2, tx, ty, pose_name, font):
    """
       Draws a UI element on the image to display pose name.

       Args:
           img (ndarray): Input image.
           x1, y1, x2, y2 (int): Coordinates of the UI rectangle.
           tx, ty (int): Text position.
           pose_name (str): Name of the pose to display.
           font (ImageFont): Font object for rendering text.

       Returns:
           ndarray: Image with the UI element.
       """
    # color = (254, 118, 136)
    color = (254, 118, 200)
    im = Image.fromarray(img)
    draw = ImageDraw.Draw(im)

    draw.rounded_rectangle((x1, y1, x2, y2), fill=color, radius=10)

    draw.text((tx, ty), f"{pose_name}", font=font, fill=(255, 255, 255))

    img = np.array(im)

    return img


def main(args):
    """
       Main function to process video, estimate poses, and annotate output.

       Args:
           args (Namespace): Parsed command-line arguments.
       """
    video_path = args.video
    os.makedirs(args.output_path, exist_ok=True)
    estimator = PoseEstimator(asone.YOLOV7_W6_POSE, weights=args.weights, use_cuda=args.use_cuda)
    cap = cv2.VideoCapture(video_path)
    width = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    height = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    fw, fh = int(cap.get(3)), int(cap.get(4))
    FPS = cap.get(cv2.CAP_PROP_FPS)

    if args.save:
        video_writer = cv2.VideoWriter(
            os.path.join(args.output_path, os.path.basename(video_path)),
            cv2.VideoWriter_fourcc(*"mp4v"),
            FPS,
            (int(width), int(height)),
        )

    frame_no = 1
    fontpath = "asone/sfpro.ttf"
    font = ImageFont.truetype(fontpath, 20)
    tf_model = tensorflow.keras.models.load_model('asone/shopliftingmodel.h5')
    sequence = []
    keypoints = []
    pose_name = ''
    posename_list = []
    actions = np.array(['Shoplifting', 'Normal State'])
    j = 1
    seq = 30

    # Load display config for box_thickness and font_scale
    config_path = os.path.join(os.path.dirname(__file__), '../configs/device_config.yaml')
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    display_cfg = config.get('display', {})
    box_thickness = int(display_cfg.get('box_thickness', 2))
    font_scale = float(display_cfg.get('font_scale', 0.55))

    while True:

        ret, img = cap.read()
        if not ret:
            break

        output = estimator.estimate_image(img)
        print("Kpts Shape1", output.shape)

        if j <= seq:
            for idx in range(output.shape[0]):
                kpts = output[idx, 7:].T
                plot_skeleton_kpts(img, kpts, 3)
                sequence.append(kpts.tolist())

        if len(sequence) == 30:
            result = tf_model.predict(np.expand_dims(sequence, axis=0))
            pose_name = actions[np.argmax(result)]
            keypoints.append(sequence)
            posename_list.append(pose_name)
            # print(sequence)
            # print(keypoints)
            # print(pose_name)
            # print(posename_list)
        if j == seq:
            sequence = []
            j = 0
        j += 1
        xstart = (fw // 2)
        ystart = (fh - 100)
        yend = (fh - 70)

        # Define colors for bounding box and text based on the detected pose
        label_color = [0, 0, 255] if pose_name == "Shoplifting" else [0, 255, 0]
        label_text = "Shoplifting" if pose_name == "Shoplifting" else "Normal State"

        for idx in range(output.shape[0]):
            # Extract bounding box coordinates and plot it
            bbox = output[idx, :7]  # Bounding box coordinates: x1, y1, x2, y2
            plot_one_box_kpt(bbox, img, color=label_color, label=label_text, line_thickness=box_thickness, font_scale=font_scale)

        # Draw UI to indicate pose name
        frame = draw_Ui(img, xstart, ystart, xstart + 200, yend, xstart + 10, ystart + 5, pose_name, font)

        if pose_name == "Shoplifting":
            img = draw_Ui(img, xstart, ystart, xstart + 120,
                          yend, xstart + 5, ystart + 2, pose_name, font)

        frame_no += 1
        if args.display:
            # img = cv2.resize(img, (1180, 720))
            cv2.imshow('Window', img)

        if args.save:
            video_writer.write(img)

        print(frame_no)

        if cv2.waitKey(25) & 0xFF == ord('q'):
            break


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
