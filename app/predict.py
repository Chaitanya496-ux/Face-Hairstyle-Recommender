import numpy as np
import keras
from keras.preprocessing import image
from keras.applications.efficientnet import preprocess_input

MODEL_PATH = '../models/face_shape_model.keras'

try:
    model = keras.models.load_model(MODEL_PATH)
except:
    model = None

CLASS_NAMES = ['Heart', 'Oblong', 'Oval', 'Round', 'Square']

def predict_face_shape(img_path):
    if model is None:
        raise RuntimeError("Model loading failed.")

    img = image.load_img(img_path, target_size=(260, 260))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = preprocess_input(img_array)

    predictions = model.predict(img_array, verbose=0)
    predicted_index = np.argmax(predictions[0])
    
    result_label = CLASS_NAMES[predicted_index]
    confidence_score = float(np.max(predictions[0]) * 100)
    
    return result_label, confidence_score