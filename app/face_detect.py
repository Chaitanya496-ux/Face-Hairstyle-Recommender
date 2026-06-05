import cv2
import numpy as np

def extract_face(image_path):
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    
    image = cv2.imread(image_path)
    if image is None:
        return None
        
    grayscale_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(grayscale_image, scaleFactor=1.1, minNeighbors=4)
    
    if len(faces) > 0:
        (x, y, w, h) = faces[0]
        
        offset = int(0.1 * h)
        y_start = max(0, y - offset)
        y_end = min(image.shape[0], y + h + offset)
        x_start = max(0, x - offset)
        x_end = min(image.shape[1], x + w + offset)
        
        face_crop = image[y_start:y_end, x_start:x_end]
        return face_crop
    
    return image