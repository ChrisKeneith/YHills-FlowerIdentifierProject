import json
import gradio as gr
import numpy as np
import tensorflow as tf
from PIL import Image

IMG_SIZE = (224, 224)
THRESHOLD = 0.65

model = tf.keras.models.load_model("flower_mobilenetv2_best.keras")
with open("class_names.json") as f:
    class_names = json.load(f)


def predict_flower(img: Image.Image):
    if img is None:
        return {}, "Please upload a flower photo."

    arr = np.asarray(img.convert("RGB").resize(IMG_SIZE), dtype=np.float32)
    probs = model.predict(arr[None, ...], verbose=0)[0]
    scores = {name: float(p) for name, p in zip(class_names, probs)}

    best_cls = max(scores, key=scores.get)
    best_conf = scores[best_cls]

    if best_conf < THRESHOLD:
        scores["Not sure"] = float(1.0 - best_conf)
        msg = (
            f"**Not sure** (top guess: {best_cls} at {best_conf:.0%}, "
            f"below {THRESHOLD:.0%}). Try a clearer close-up or check if it is outside the 5 classes."
        )
    else:
        msg = f"Best match: **{best_cls}** ({best_conf:.0%} confidence)."

    return scores, msg


demo = gr.Interface(
    fn=predict_flower,
    inputs=gr.Image(type="pil", image_mode="RGB", label="Upload a flower photo"),
    outputs=[
        gr.Label(num_top_classes=3, label="Predictions"),
        gr.Markdown(),
    ],
    title="Flower Identifier (MobileNetV2)",
    description="Classifies daisy, dandelion, roses, sunflowers, and tulips with a confidence fallback.",
)

if __name__ == "__main__":
    demo.launch()
