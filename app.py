import os
import json

from flask import Flask, render_template, request, jsonify
from PIL import Image
import numpy as np
import tensorflow as tf

app = Flask(__name__)

IMG_SIZE = (224, 224)
###########################
USE_PRETRAINED = False
###########################
if USE_PRETRAINED:
    MODEL_PATH = os.path.join("saved_models", "mobilenet_leaf.h5")
else:
    MODEL_PATH = os.path.join("saved_models", "scratch_model.h5")

print("Loading model from:", MODEL_PATH)
model = tf.keras.models.load_model(MODEL_PATH)

with open(os.path.join("saved_models", "labels.json")) as f:
    CLASS_INDICES = json.load(f)

IDX_TO_LABEL = {v: k for k, v in CLASS_INDICES.items()}


def nice_label(raw: str) -> str:
    """Turn 'Tomato_Yellow_Leaf_Curl_Virus' into 'Tomato Yellow Leaf Curl Virus'."""
    return raw.replace("_", " ")



# Disease info 
DISEASE_INFO = {
    "Bacterial_spot": (
        "Bacterial spot produces small, water-soaked lesions that become dark and scabby. "
        "Use certified disease-free seed, avoid overhead irrigation, remove severely infected plants, "
        "and apply copper-based bactericides if recommended by local guidelines."
    ),
    "Early_blight": (
        "Early blight causes concentric brown rings on older leaves, often with yellow halos. "
        "Rotate crops, avoid planting tomatoes in the same soil every year, remove infected leaf debris, "
        "and use fungicides such as chlorothalonil or mancozeb as per label directions."
    ),
    "Late_blight": (
        "Late blight causes dark, water-soaked lesions with a pale edge and can rapidly destroy foliage and fruit. "
        "Use resistant varieties if available, destroy infected plant material, avoid overhead watering, "
        "and apply systemic fungicides according to local recommendations at the first sign of disease."
    ),
    "Leaf_Mold": (
        "Leaf mold appears as pale spots on the upper surface of leaves and olive-green to brown mold on the underside. "
        "Provide good air circulation in the crop, reduce humidity in protected structures, avoid overhead irrigation, "
        "and use fungicides if disease pressure is high."
    ),
    "Septoria_leaf_spot": (
        "Septoria leaf spot produces many small, circular spots with dark borders and gray centers. "
        "Remove infected lower leaves, stake plants to improve air flow, avoid wetting foliage, "
        "and apply protective fungicides on a schedule during wet weather."
    ),
    "Target_Spot": (
        "Target spot shows circular leaf lesions with concentric rings that resemble a target. "
        "Avoid excessive nitrogen fertilization, remove and destroy infected leaves, "
        "and apply recommended fungicides when conditions favor disease development."
    ),
    "Tomato_Yellow_Leaf_Curl_Virus": (
        "Tomato yellow leaf curl virus causes upward-curled leaves, stunting, and reduced fruit set. "
        "The virus is transmitted by whiteflies. Control whitefly populations, remove infected plants, "
        "use virus-tolerant varieties where available, and avoid planting near alternate host weeds."
    ),
    "Tomato_mosaic_virus": (
        "Tomato mosaic virus causes mottling, distortion, and stunted growth. "
        "It spreads through contaminated tools, hands, and plant material. "
        "Disinfect tools, avoid tobacco use around plants, remove infected plants, and use certified virus-free seed."
    ),
    "Two-spotted_spider_mite": (
        "Two-spotted spider mites cause fine speckling and bronzing on leaves, often with webbing on the underside. "
        "Keep plants well watered, regularly inspect the underside of leaves, use strong water sprays to knock mites off, "
        "and apply miticides or biological controls (e.g., predatory mites) if needed."
    ),
    "healthy": (
        "The leaf appears healthy with no major disease symptoms. "
        "Maintain good cultural practices: balanced fertilization, proper spacing for air flow, "
        "regular monitoring, and timely removal of any diseased leaves you may see later."
    ),
}

# Routes

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/diseases")
def diseases_page():
    diseases = [{"name": nice_label(k), "info": v} for k, v in DISEASE_INFO.items()]
    return render_template("diseases.html", diseases=diseases)


@app.route("/predict", methods=["POST"])
def predict():
    if "file" not in request.files:
        return jsonify({"success": False, "error": "No file part"}), 400

    file = request.files["file"]
    if file.filename == "":
        return jsonify({"success": False, "error": "No selected file"}), 400

    try:
        # Preprocess image
        img = Image.open(file.stream).convert("RGB")
        img = img.resize(IMG_SIZE)
        arr = np.array(img) / 255.0
        arr = np.expand_dims(arr, axis=0) 

        # Model prediction 
        probs = model.predict(arr)[0] 
        pred_idx = int(np.argmax(probs))
        pred_label_raw = IDX_TO_LABEL.get(pred_idx, str(pred_idx))
        pred_label_pretty = nice_label(pred_label_raw)
        confidence = float(probs[pred_idx])

        # top-3 classes
        top_indices = probs.argsort()[-3:][::-1]
        top3 = []
        for i in top_indices:
            i = int(i)
            raw = IDX_TO_LABEL.get(i, str(i))
            top3.append(
                {
                    "label": nice_label(raw),
                    "prob": float(probs[i]),
                }
            )

        care_text = DISEASE_INFO.get(
            pred_label_raw,
            "General good agronomic practices are recommended.",
        )

        return jsonify(
            {
                "success": True,
                "label": pred_label_pretty,  
                "raw_label": pred_label_raw, 
                "confidence": confidence,
                "top3": top3,
                "care": care_text,
            }
        )

    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5001, debug=True)