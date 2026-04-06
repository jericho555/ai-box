import asone
from asone import PoseEstimator
from .utils import draw_kpts
import cv2
import argparse
import time
import os
import math
import numpy as np
from PIL import ImageFont, ImageDraw, Image
import random
import tensorflow


def plot_one_box_kpt(x, im, color=None, label=None, line_thickness=3, kpts=None, steps=2, orig_shape=None):
    # Plots one bounding box on image 'im' using OpenCV
    assert im.data.contiguous, 'Image not contiguous. Apply np.ascontiguousarray(im) to plot_on_box() input image.'
    tl = line_thickness or round(0.002 * (im.shape[0] + im.shape[1]) / 2) + 1  # line/font thickness
    color = color or [random.randint(0, 255) for _ in range(3)]
    c1, c2 = (int(x[0]), int(x[1])), (int(x[2]), int(x[3]))
    cv2.rectangle(im, c1, c2, (255, 0, 0), thickness=tl * 1 // 3, lineType=cv2.LINE_AA)
    if label:
        tf = max(tl - 1, 1)
        t_size = cv2.getTextSize(label, 0, fontScale=tl / 6, thickness=tf)[0]
        c2 = c1[0] + t_size[0], c1[1] - t_size[1] - 3
        cv2.rectangle(im, c1, c2, color, -1, cv2.LINE_AA)  # filled
        cv2.putText(im, label, (c1[0], c1[1] - 2), 0, tl / 6, [225, 255, 255], thickness=tf // 2, lineType=cv2.LINE_AA)


def plot_skeleton_kpts(im, kpts, steps, orig_shape=None):
    #Plot the skeleton and keypointsfor coco datatset
    palette = np.array([[255, 128, 0], [255, 153, 51], [255, 178, 102],
                        [230, 230, 0], [255, 153, 255], [153, 204, 255],
                        [255, 102, 255], [255, 51, 255], [102, 178, 255],
                        [51, 153, 255], [255, 153, 153], [255, 102, 102],
                        [255, 51, 51], [153, 255, 153], [102, 255, 102],
                        [51, 255, 51], [0, 255, 0], [0, 0, 255], [255, 0, 0],
                        [255, 255, 255]])

    skeleton = [[16, 14], [14, 12], [17, 15], [15, 13], [12, 13], [6, 12],
                [7, 13], [6, 7], [6, 8], [7, 9], [8, 10], [9, 11], [2, 3],
                [1, 2], [1, 3], [2, 4], [3, 5], [4, 6], [5, 7]]

    pose_limb_color = palette[[9, 9, 9, 9, 7, 7, 7, 0, 0, 0, 0, 0, 16, 16, 16, 16, 16, 16, 16]]
    pose_kpt_color = palette[[16, 16, 16, 16, 16, 0, 0, 0, 0, 0, 0, 9, 9, 9, 9, 9, 9]]
    radius = 5
    num_kpts = len(kpts) // steps

    for kid in range(num_kpts):
        r, g, b = pose_kpt_color[kid]
        x_coord, y_coord = kpts[steps * kid], kpts[steps * kid + 1]
        if not (x_coord % 640 == 0 or y_coord % 640 == 0):
            if steps == 3:
                conf = kpts[steps * kid + 2]
                if conf < 0.5:
                    continue
            cv2.circle(im, (int(x_coord), int(y_coord)), radius, (int(r), int(g), int(b)), -1)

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
        cv2.line(im, pos1, pos2, (int(r), int(g), int(b)), thickness=2)


def draw_Ui(img, x1, y1, x2, y2, tx, ty, pose_name, font):
    #color = (254, 118, 136)
    color = (254, 118, 200)
    im = Image.fromarray(img)
    draw = ImageDraw.Draw(im)

    draw.rounded_rectangle((x1, y1, x2, y2), fill=color, radius=10)

    draw.text((tx, ty), f"{pose_name}", font=font, fill=(255, 255, 255))

    img = np.array(im)

    return img


def main(args):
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
    tic = time.time()

    prevTime = 0
    fframe_num = 0
    frame_count, total_fps = 0, 0
    bcount = 0
    direction = 0
    fontpath = "asone/sfpro.ttf"
    font = ImageFont.truetype(fontpath, 20)
    tf_model = tensorflow.keras.models.load_model('asone/shopliftingmodel.h5')
    sequence = []
    keypoints = []
    pose_name = ''
    posename_list = []
    actions = np.array(['Shoplifting', 'Normal State'])
    label_map = {label: num for num, label in enumerate(actions)}
    j = 1
    seq = 30
    while True:
        start_time = time.time()

        ret, img = cap.read()
        if not ret:
            break
        frame = img.copy()

        output = estimator.estimate_image(img)
        key_points = output.copy()
        print("Kpts Shape1", output.shape)

        currTime = time.time()
        fps = 1 / (currTime - prevTime)
        prevTime = currTime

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
            print(sequence)
            print(keypoints)
            print(pose_name)
            print(posename_list)
        if j == seq:
            sequence = []
            j = 0
        j += 1
        xstart = (fw // 2)
        ystart = (fh - 100)
        yend = (fh - 70)

        if pose_name == "Shoplifting":
            img = draw_Ui(img, xstart, ystart, xstart + 120,
                          yend, xstart + 5, ystart + 2, pose_name, font)

        elif pose_name == "Normal State":
            img = draw_Ui(img, xstart, ystart, xstart + 180,
                          yend, xstart + 5, ystart + 2, pose_name, font)

        frame_no += 1
        if args.display:
            cv2.imshow('Window', img)

        if args.save:
            video_writer.write(img)

        # frame_no += 1       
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
