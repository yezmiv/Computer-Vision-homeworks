import os
import cv2
import numpy as np
import scipy.io as sio

BASE_DIR = "BSDS500/data"

def list_images(split, base_dir=BASE_DIR):
    img_dir = os.path.join(base_dir, "images", split)
    return sorted(f for f in os.listdir(img_dir) if f.endswith(".jpg")) #search only for the images with .jpgand return sorted list 


def load_image(split, img_name, base_dir=BASE_DIR): #load the image and convert it to rgb 
    path = os.path.join(base_dir, "images", split, img_name)
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def load_ground_truths(split, img_name, base_dir=BASE_DIR): #load all the human annotations for a given image and return a list of label maps
    path = os.path.join(base_dir, "groundTruth", split, img_name.replace(".jpg", ".mat"))
    gt = sio.loadmat(path)["groundTruth"]
    return [gt[0, i]["Segmentation"][0, 0].astype(np.int32) for i in range(gt.shape[1])]
