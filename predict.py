import sys
import numpy as np
from PIL import Image
from tensorflow.keras.models import load_model

CLASS_NAMES = [
    "Pepper__bell___Bacterial_spot", "Pepper__bell___healthy",
    "Potato___Early_blight", "Potato___Late_blight", "Potato___healthy",
    "Tomato_Bacterial_spot", "Tomato_Early_blight", "Tomato_Late_blight",
    "Tomato_Leaf_Mold", "Tomato_Septoria_leaf_spot",
    "Tomato_Spider_mites_Two_spotted_spider_mite", "Tomato__Target_Spot",
    "Tomato__Tomato_YellowLeaf__Curl_Virus", "Tomato__Tomato_mosaic_virus",
    "Tomato_healthy",
]

model = load_model("models/best_model_finetuned.keras")

img = Image.open(sys.argv[1]).convert("RGB").resize((224, 224))
x = np.expand_dims(np.array(img) / 255.0, axis=0)

probs = model.predict(x)[0]
top = int(np.argmax(probs))
print(f"Prediction: {CLASS_NAMES[top]} ({probs[top] * 100:.1f}%)")
