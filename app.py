
import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image, ImageOps

# Load trained model
model = tf.keras.models.load_model("mnist_digit_model.keras")

# Page configuration
st.set_page_config(
    page_title="AI Digit Recognition",
    page_icon="",
    layout="centered"
)

# Application title
st.title(" Handwritten Digit Recognition")
st.write("Draw a digit from 0 to 9 and let AI recognize it.")

st.success("AI Model Loaded Successfully!")


from streamlit_drawable_canvas import st_canvas

st.subheader("Draw Your Digit Below")

from streamlit_drawable_canvas import st_canvas

st.subheader("Draw Your Digit")

# Create two columns
canvas_col, tools_col = st.columns([4, 1])

with canvas_col:
    canvas_result = st_canvas(
        fill_color="black",
        stroke_width=15,
        stroke_color="white",
        background_color="black",
        height=280,
        width=280,
        drawing_mode="freedraw",
        key="digit_canvas",
        update_streamlit=True,
        return_image_data=True
    )
with tools_col:
    st.write("### Tools")

    if st.button("↶ Undo", use_container_width=True):
        if st.session_state.history_index > 0:
            st.session_state.history_index -= 1
            st.rerun()

    if st.button("↷ Redo", use_container_width=True):
        if st.session_state.history_index < len(st.session_state.drawing_history) - 1:
            st.session_state.history_index += 1
            st.rerun()

    if st.button("🗑️ Clear", use_container_width=True):
        st.session_state.drawing_history = []
        st.session_state.history_index = -1
        st.rerun()

if st.button("Predict Digit"):

    if canvas_result.image_data is not None:

        # Convert canvas to grayscale
        image = Image.fromarray(
            canvas_result.image_data.astype("uint8")
        ).convert("L")

        # Convert to NumPy array
        image_array = np.array(image)

        # Find handwritten pixels
        coords = np.argwhere(image_array > 20)

        if len(coords) == 0:
            st.warning("Please draw a digit first.")

        else:
            # Crop empty space around digit
            y_min, x_min = coords.min(axis=0)
            y_max, x_max = coords.max(axis=0)

            cropped = image.crop(
                (x_min, y_min, x_max + 1, y_max + 1)
            )

            # Resize while maintaining aspect ratio
            cropped.thumbnail((20, 20), Image.Resampling.LANCZOS)

            # Create a black 28x28 image
            final_image = Image.new("L", (28, 28), 0)

            # Center the digit
            x_offset = (28 - cropped.width) // 2
            y_offset = (28 - cropped.height) // 2

            final_image.paste(cropped, (x_offset, y_offset))

            # Normalize
            image_array = np.array(final_image) / 255.0

            # Predict
            image_array = image_array.reshape(1, 28, 28)

            prediction = model.predict(image_array, verbose=0)

            predicted_digit = np.argmax(prediction[0])
            confidence = np.max(prediction[0]) * 100

            st.success(f"Predicted Digit: {predicted_digit}")
            st.write(f"Confidence: {confidence:.2f}%")
