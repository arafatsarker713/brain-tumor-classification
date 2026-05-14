import streamlit as st

import tensorflow as tf

import numpy as np

from PIL import Image

model = tf.keras.models.load_model(
    "brain_tumor_model.h5"
)

classes = [
    "Glioma Tumor",
    "Meningioma Tumor",
    "No Tumor",
    "Pituitary Tumor"
]

st.title("Brain Tumor Classification")

st.write("Upload MRI Image")

uploaded_file = st.file_uploader(
    "Choose MRI Image",
    type=["jpg","png","jpeg"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file)

    st.image(
        image,
        caption="Uploaded MRI Image"
    )

    image = image.resize((224,224))

    img_array = np.array(image)/255.0

    img_array = np.expand_dims(
        img_array,
        axis=0
    )

    prediction = model.predict(img_array)

    predicted_class = classes[
        np.argmax(prediction)
    ]

    confidence = np.max(prediction)*100

    st.success(
        f"Prediction: {predicted_class}"
    )

    st.info(
        f"Confidence: {confidence:.2f}%"
    )

    st.bar_chart(prediction[0])

st.warning(
    "This is a research prototype only. "
    "Not a clinical diagnostic tool."
)