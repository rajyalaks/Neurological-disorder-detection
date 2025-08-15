import os
import joblib
from collections import Counter

# ✅ Load models and encoders once
BASE_DIR = os.path.dirname(__file__)
model_path = lambda name: os.path.join(BASE_DIR, 'models', name)

voice_model = joblib.load(model_path('voice_model.pkl'))
voice_encoder = joblib.load(model_path('voice_encoder.pkl'))

typing_model = joblib.load(model_path('typing_model.pkl'))
typing_encoder = joblib.load(model_path('typing_encoder.pkl'))

face_model = joblib.load(model_path('face_model.pkl'))
face_encoder = joblib.load(model_path('face_encoder.pkl'))

#  Main function
def run_synapsense(voice=None, face=None, typing=None):
    predictions = []
    confidences = []

    #  Voice prediction
    if voice is not None and len(voice) == 13:
        try:
            pred = voice_model.predict([voice])[0]
            label = voice_encoder.inverse_transform([pred])[0]
            conf = max(voice_model.predict_proba([voice])[0])
            predictions.append(label)
            confidences.append(conf)
        except Exception as e:
            print(f"[Voice] Prediction error: {e}")

    #  Face prediction
    if face is not None and len(face) == 4:
        try:
            pred = face_model.predict([face])[0]
            label = face_encoder.inverse_transform([pred])[0]
            conf = max(face_model.predict_proba([face])[0])
            predictions.append(label)
            confidences.append(conf)
        except Exception as e:
            print(f"[Face] Prediction error: {e}")

    # Typing prediction
    if typing is not None and len(typing) == 5:
        try:
            pred = typing_model.predict([typing])[0]
            label = typing_encoder.inverse_transform([pred])[0]
            conf = max(typing_model.predict_proba([typing])[0])
            predictions.append(label)
            confidences.append(conf)
        except Exception as e:
            print(f"[Typing] Prediction error: {e}")

    #  No valid inputs
    if not predictions:
        return "No valid input", 0.0

    #  Majority vote logic
    final_label = Counter(predictions).most_common(1)[0][0]
    avg_confidence = round((sum(confidences) / len(confidences)) * 100, 2)

    return final_label, avg_confidence
