import gradio as gr
import tensorflow as tf
from tensorflow.keras import layers, models
import numpy as np
from PIL import Image

# ----------------------
# 1. Define / Load Model
# ----------------------
model = models.Sequential([
    layers.Conv2D(32, (3,3), activation='relu', input_shape=(64,64,3)),
    layers.MaxPooling2D((2,2)),

    layers.Conv2D(64, (3,3), activation='relu'), 
    layers.MaxPooling2D((2,2)),

    layers.Flatten(),
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.3),
    layers.Dense(6, activation='softmax')   # 6 classes
])

# Load trained weights (after training & saving your model)
# model.load_weights("cnn_model.h5")   # uncomment after training

# ----------------------
# 2. Class Labels
# ----------------------
class_names = ['buildings', 'forest', 'glacier', 'mountain', 'sea', 'street']  
# 🔼 Replace with your actual class names

# ----------------------
# 3. Prediction Function
# ----------------------
def predict(image):
    img = Image.fromarray(image).resize((64,64))   # resize to model input
    img_array = np.array(img) / 255.0              # normalize
    img_array = np.expand_dims(img_array, axis=0)  # add batch dim

    preds = model.predict(img_array)
    confidences = {class_names[i]: float(preds[0][i]) for i in range(len(class_names))}
    return confidences

# ----------------------
# 4. Gradio Interface
# ----------------------
demo = gr.Interface(
    fn=predict,
    inputs=gr.Image(type="numpy"),
    outputs=gr.Label(num_top_classes=3),  # shows top 3 predictions
    title="CNN Image Classifier",
    description="Upload an image and the CNN will predict its class."
)

# ----------------------
# 5. Launch
# ----------------------
demo.launch()
