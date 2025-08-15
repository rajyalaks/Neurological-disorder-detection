from django.shortcuts import render
from .detector import run_synapsense
from PIL import Image
import numpy as np

def parse_input(input_str, expected_length):
    try:
        values = [float(x.strip()) for x in input_str.split(",")]
        if len(values) != expected_length:
            return None
        return values
    except:
        return None

def upload_detect(request):
    if request.method == 'POST':
        #  Live input fields (hidden form inputs)
        face_input = request.POST.get('face_image', '')
        voice_input = request.POST.get('voice_file', '')
        typing_input = request.POST.get('typing_data', '')

        #  File uploads
        uploaded_face = request.FILES.get('uploaded_face')
        uploaded_voice = request.FILES.get('uploaded_voice')
        uploaded_typing = request.FILES.get('uploaded_typing')

        #  FACE
        face_vector = None
        if uploaded_face:
            try:
                img = Image.open(uploaded_face).resize((64, 64)).convert('L')
                arr = np.array(img).flatten()[:4]
                face_vector = (arr / 255.0).tolist()
            except:
                pass
        else:
            face_vector = parse_input(face_input, 4)

        #  VOICE
        voice_vector = None
        if uploaded_voice:
            # Simulate or extract features from uploaded_voice
            voice_vector = [0.2,0.3,0.1,0.4,0.3,0.1,0.5,0.4,0.2,0.1,0.3,0.4,0.6]  # TODO: Extract real
        else:
            voice_vector = parse_input(voice_input, 13)

        # TYPING
        typing_vector = None
        if uploaded_typing:
            try:
                text = uploaded_typing.read().decode('utf-8')
                typing_vector = [0.1, 0.3, 0.5, 0.2, 0.4]  # Simulate from file
            except:
                pass
        else:
            typing_vector = parse_input(typing_input, 5)

        #  Predict using whatever is available
        prediction, confidence = run_synapsense(
            voice=voice_vector,
            face=face_vector,
            typing=typing_vector
        )

        context = {
            'detection': {
                'result': prediction,
                'confidence': confidence
            },
            'error': None
        }

        if prediction == "No valid input":
            context['error'] = " Please provide valid Face (4), Voice (13), or Typing (5) input."

        return render(request, 'ai_detector/result.html', context)

    return render(request, 'ai_detector/upload.html')
