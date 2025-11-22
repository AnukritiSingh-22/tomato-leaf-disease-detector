# model_utils.py
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing import image
import json
import os

LABELS_JSON = "saved_models/labels.json" 

IMG_SIZE = (224, 224)  # MobileNetV2 default input size

def load_labels():
    if not os.path.exists(LABELS_JSON):
        raise FileNotFoundError(f"{LABELS_JSON} not found. Train model first.")
    with open(LABELS_JSON, "r") as f:
        labels = json.load(f)
    return labels  

def preprocess_img_from_pil(pil_img):
    """
    Input: PIL.Image
    Output: numpy array shaped (1, 224,224,3) ready for model.predict
    """
    img = pil_img.convert("RGB").resize(IMG_SIZE)
    arr = image.img_to_array(img)  
    arr = tf.keras.applications.mobilenet_v2.preprocess_input(arr)
    arr = np.expand_dims(arr, 0)
    return arr

def decode_prediction(pred_vector, labels_dict):
    """
    pred_vector: 1D numpy array of probabilities (shape: num_classes)
    labels_dict: dict mapping index (string or int) -> class name
    returns: (class_name, confidence)
    """
    idx = int(np.argmax(pred_vector))
    conf = float(pred_vector[idx])
    # labels_dict might have string keys; ensure int->str mapping
    name = labels_dict.get(str(idx)) or labels_dict.get(idx) or str(idx)
    return name, conf
