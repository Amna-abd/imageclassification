import cv2
import numpy as np
import streamlit as st
from tensorflow.keras.applications.mobilenet_v2 import (
    MobileNetV2,
    preprocess_input,
    decode_predictions
)
from PIL import Image


def load_model():
    model = MobileNetV2(weights="imagenet")
    return model

def preprocess_image(image):
    img = np.array(image) #represents image as array
    img = cv2.resize(img, (224, 224))#recsizes image to 224x224 pixels(cuz we can give him any size image but model only accepts 224x224)
    img = preprocess_input(img)
    img = np.expand_dims(img, axis=0)#the model accepts a batch of images, even if it's just one image, so we add an extra dimension
    return img

def classify_image(model, image):
    try:
        processed_image = preprocess_image(image)
        predictions = model.predict(processed_image)
        decoded_predictions = decode_predictions(predictions, top=3)[0] #top 3 predictions
        return decoded_predictions
    except Exception as e:
        st.error(f"Error classifying image: {str(e)}")
        return None
    
def main():
    st.set_page_config(page_title="AI Image Classifier", page_icon="🖼️", layout="centered")
    
    st.title("AI Image Classifier")
    st.write("Upload an image and let AI tell you what is in it!")#to create the web page 
    @st.cache_resource #caches the model so it doesn't reload every time
    def load_cached_model():
        return load_model()
    
    model = load_cached_model()
    
    uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "png"])
    
    if uploaded_file is not None:
        image = st.image(#displaying the image on the screen
            uploaded_file, caption="Uploaded Image", use_container_width=True#use all the width of the screen
        )
        btn = st.button("Classify Image")
        
        if btn:
            with st.spinner("Analyzing Image..."):
                image = Image.open(uploaded_file)
                predictions = classify_image(model, image)
                
                if predictions:
                    st.subheader("Predictions")
                    for _, label, score in predictions: 
                        st.write(f"**{label}**: {score:.2%}")
                        
                        
if __name__ == "__main__":
    main()
     


