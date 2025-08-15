import json
import os
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import accuracy_score

BASE_DIR = os.path.dirname(__file__)
json_path = os.path.join(BASE_DIR, 'structured_datasets.json')
MODEL_DIR = os.path.join(BASE_DIR, 'models')
os.makedirs(MODEL_DIR, exist_ok=True)

if not os.path.exists(json_path):
    raise FileNotFoundError(f"❌ JSON dataset not found at {json_path}")

with open(json_path, 'r') as f:
    datasets = json.load(f)

def train_model(name, data, features, model):
    print(f"\n📦 Training {name} model...")

    df = pd.DataFrame(data)
    if 'label' not in df.columns:
        raise ValueError(f"❌ 'label' column missing in {name} dataset")

    X = df[features]
    y = df['label']

    le = LabelEncoder()
    y_encoded = le.fit_transform(y)
    joblib.dump(le, os.path.join(MODEL_DIR, f"{name}_encoder.pkl"))

    X_train, X_test, y_train, y_test = train_test_split(X, y_encoded, test_size=0.2, random_state=42)
    calibrated_model = CalibratedClassifierCV(model)
    calibrated_model.fit(X_train, y_train)

    joblib.dump(calibrated_model, os.path.join(MODEL_DIR, f"{name}_model.pkl"))

    preds = calibrated_model.predict(X_test)
    acc = accuracy_score(y_test, preds)
    print(f"✅ {name.capitalize()} model trained! Accuracy: {acc:.2%}")

train_model("voice", datasets["voice_data"], [f"mfcc_{i}" for i in range(13)], RandomForestClassifier())
train_model("typing", datasets["typing_data"], [f"typing_{i}" for i in range(5)], LogisticRegression(max_iter=1000))
train_model("face", datasets["face_data"], [f"face_{i}" for i in range(4)], DecisionTreeClassifier())
