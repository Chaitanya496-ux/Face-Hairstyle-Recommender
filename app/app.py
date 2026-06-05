import streamlit as st
import os
import cv2
import numpy as np
import time
from PIL import Image
from predict import predict_face_shape
from face_detect import extract_face

st.set_page_config(
    page_title="AI Hairstyle Recommender",
    page_icon="✂️",
    layout="centered"
)

st.markdown("""
    <style>
    .stButton>button {
        width: 100%;
        border-radius: 5px;
        height: 3em;
        background-color: #ff4b4b;
        color: white;
        font-weight: bold;
    }
    .hairstyle-img {
        border-radius: 10px;
        margin-bottom: 10px;
    }
    </style>
    """, unsafe_allow_html=True)

st.title("✂️ AI Hairstyle Recommender")
st.write("Professional face shape analysis and hairstyle recommendations powered by Deep Learning.")

recommendations = {
    'Heart': {
        'desc': "Your forehead is wider than your jawline, tapering to a narrow chin. The goal is to balance the silhouette.",
        'styles': "Side-swept bangs, Crew cut, Textured Fringe, or Medium-length hair."
    },
    'Oblong': {
        'desc': "The face is longer than it is wide. Avoid excessive volume on top to prevent making the face look longer.",
        'styles': "Side part, Buzz cut, Fringe up, or hairstyles with more volume on the sides."
    },
    'Oval': {
        'desc': "Considered the most versatile face shape. Most hairstyles will complement your features.",
        'styles': "Pompadour, Undercut, Side Part, Quiff, or a Slick Back."
    },
    'Round': {
        'desc': "The face is characterized by soft features and a similar width and length. Aim for height to elongate the face.",
        'styles': "High Fade with Quiff, Undercut, Faux Hawk, or Spiky styles."
    },
    'Square': {
        'desc': "A prominent, sharp jawline is your defining feature. Soft textured styles work best to balance the angles.",
        'styles': "Buzz cut, Messy top, Classic Side Part, or Short Back and Sides."
    }
}

input_method = st.radio("Select Input Method:", ("Upload Image", "Use Webcam"))
captured_img = None

if input_method == "Upload Image":
    file = st.file_uploader("Upload a clear front-facing portrait", type=["jpg", "jpeg", "png"])
    if file:
        captured_img = Image.open(file)
else:
    webcam_capture = st.camera_input("Capture a live portrait")
    if webcam_capture:
        captured_img = Image.open(webcam_capture)

if captured_img:
    st.image(captured_img, caption="Source Image", use_container_width=True)
    
    if st.button("🚀 Run Analysis"):
        with st.spinner('Analyzing facial geometry...'):
            temp_file = f"temp_{int(time.time())}.jpg"
            
            try:
                if captured_img.mode in ("RGBA", "P"):
                    captured_img = captured_img.convert("RGB")
                
                captured_img.save(temp_file, "JPEG")
                
                cropped_face = extract_face(temp_file)
                
                if cropped_face is not None:
                    cv2.imwrite(temp_file, cropped_face)
                    st.image(cropped_face, caption="AI Detection Area", channels="BGR", width=200)
                    
                    shape, confidence = predict_face_shape(temp_file)
                    
                    st.divider()
                    st.success(f"### Detected Face Shape: **{shape}**")
                    st.write(f"Classification Confidence: **{confidence:.2f}%**")
                    
                    info_col, style_col = st.columns(2)
                    with info_col:
                        st.subheader("💡 Analysis")
                        st.write(recommendations[shape]['desc'])
                    
                    with style_col:
                        st.subheader("💇 Recommended Styles")
                        st.write(recommendations[shape]['styles'])

                    st.divider()
                    st.subheader(f"Style Inspiration for {shape} Faces")
                    
                    asset_path = f"../assets/{shape}/"
                    
                    if os.path.exists(asset_path):
                        images = [f for f in os.listdir(asset_path) if f.lower().endswith(('.jpg', '.jpeg'))]
                        
                        if images:
                            image_cols = st.columns(3)
                            for idx, img_name in enumerate(images):
                                with image_cols[idx % 3]:
                                    style_thumb = Image.open(os.path.join(asset_path, img_name))
                                    st.image(style_thumb, use_container_width=True)
                        else:
                            st.info("Additional visual samples are currently being updated.")
                    else:
                        st.warning("Visual asset directory missing.")
                else:
                    st.error("Facial detection failed. Please ensure your face is fully visible and well-lit.")
            
            except Exception as e:
                st.error(f"System Error: {str(e)}")
            
            finally:
                if os.path.exists(temp_file):
                    try:
                        os.remove(temp_file)
                    except:
                        pass

st.divider()
st.caption("Developed by US | AI Architecture: EfficientNetB2 | v1.1")