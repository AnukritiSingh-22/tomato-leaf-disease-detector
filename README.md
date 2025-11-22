Tomato Leaf Disease Detector

A deep learning–based web application that identifies 10 different tomato leaf diseases using image classification.

The project includes:

A Custom CNN model (trained from scratch)

A MobileNetV2 transfer-learning model

A Flask backend API

A simple web UI for predictions



---

🧠 Features

Upload a tomato leaf image to get:

Predicted disease

Confidence score

Top-3 classes

Disease info + care tips


Supports 10 tomato leaf disease classes

Two models available:

Scratch CNN

MobileNetV2 (pre-trained)




---

📊 Model Performance (Scratch CNN)

Metric	Value

Train Accuracy	99.73%
Validation Accuracy	90.40%
Train Loss	0.0119
Validation Loss	0.4454
Macro F1 Score	0.90



---

🗂 Project Structure

project/
├── app.py
├── train.py
├── train_scratch.py
├── evaluate.py
├── model_utils.py
├── static/
├── templates/
└── saved_models/   (ignored in GitHub)


---

⚙️ Setup Instructions

1. Clone the repository

git clone <repo_url>
cd tomato-leaf-disease-detector

2. Create & activate virtual environment

python3 -m venv venv
source venv/bin/activate

3. Install required packages

pip install -r requirements.txt


---

▶️ Run the Web App

python3 app.py

Open in browser:

👉 http://127.0.0.1:5000/


---

🚀 Train Models

Train Scratch Model

python3 train_scratch.py

Train Transfer Learning Model

python3 train.py


---

📈 Evaluate Model

python3 evaluate.py

Generates:

Accuracy

Loss

Per-class accuracy

Confusion matrix

F1-scores



---

🛠️ Technologies Used

Python

TensorFlow / Keras

Flask

HTML / CSS / JavaScript

Google Colab (GPU training)
