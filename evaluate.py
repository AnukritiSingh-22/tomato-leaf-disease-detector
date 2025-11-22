import os
import json
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import confusion_matrix, classification_report


IMG_SIZE = (224, 224)
BATCH_SIZE = 32
######################
USE_PRETRAINED = False    
######################

if USE_PRETRAINED:
    MODEL_PATH = os.path.join("saved_models", "mobilenet_leaf.h5")
else:
    MODEL_PATH = os.path.join("saved_models", "scratch_model.h5")



# LOAD DATA

train_gen = ImageDataGenerator(rescale=1/255.).flow_from_directory(
    "data/train",
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    shuffle=False
)

val_gen = ImageDataGenerator(rescale=1/255.).flow_from_directory(
    "data/val",
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    shuffle=False
)

with open(os.path.join("saved_models", "labels.json")) as f:
    class_indices = json.load(f)

idx_to_label = {v: k for k, v in class_indices.items()}
class_names = [idx_to_label[i] for i in range(len(idx_to_label))]

print("Classes:", class_names)



# LOAD MODEL

print("\nLoading model from:", MODEL_PATH)
model = tf.keras.models.load_model(MODEL_PATH)


# OVERALL ACCURACY & LOSS

print("\nEvaluating on training set...")
train_loss, train_acc = model.evaluate(train_gen, verbose=1)

print("\nEvaluating on validation set...")
val_loss, val_acc = model.evaluate(val_gen, verbose=1)

print("\n===== OVERALL METRICS =====")
print(f"Train accuracy: {train_acc*100:.2f}%   |   Train loss: {train_loss:.4f}")
print(f"Val accuracy:   {val_acc*100:.2f}%   |   Val loss:   {val_loss:.4f}")


# CONFUSION MATRIX & PER-CLASS ACCURACY

print("\nPredicting on validation set for detailed metrics...")
val_gen.reset()
pred_probs = model.predict(val_gen)
pred_classes = np.argmax(pred_probs, axis=1)
true_classes = val_gen.classes

cm = confusion_matrix(true_classes, pred_classes)

print("\n===== CONFUSION MATRIX =====")
print("Class order:", class_names)
print(cm)

print("\n===== PER-CLASS ACCURACY =====")
for i, name in enumerate(class_names):
    mask = (true_classes == i)
    total = np.sum(mask)
    correct = np.sum(pred_classes[mask] == i)
    acc = correct / total if total > 0 else 0.0
    print(f"{name:30s}: {acc*100:.2f}%  ({correct}/{total})")

print("\n===== CLASSIFICATION REPORT =====")
print(classification_report(true_classes, pred_classes, target_names=class_names))