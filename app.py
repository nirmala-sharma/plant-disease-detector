# Plant Disease Detector - Gradio app for Hugging Face Spaces

import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"   # hide TensorFlow's info messages

import json
import numpy as np
import tensorflow as tf
import gradio as gr
import matplotlib
matplotlib.use("Agg")                      # draw charts without a screen
import matplotlib.pyplot as plt
from PIL import Image

IMG_SIZE = 224

# 1. Load the trained model and class names (once, at startup)
model = tf.keras.models.load_model("plant_model.keras", compile=False)

with open("class_names.json") as f:
    class_names = json.load(f)

# Parts of the model needed for the heatmap
base_model = next(l for l in model.layers if "mobilenet" in l.name.lower())
pool_layer = next(l for l in model.layers if isinstance(l, tf.keras.layers.GlobalAveragePooling2D))
output_layer = [l for l in model.layers if isinstance(l, tf.keras.layers.Dense)][-1]


def pretty(name):
    """'Tomato___Leaf_Mold' -> 'Tomato - Leaf Mold'"""
    plant, _, condition = name.partition("___")
    return f"{plant.replace('_', ' ')} - {condition.replace('_', ' ')}"


# 2. Heatmap (Grad-CAM): where did the model look?
def make_heatmap(x, class_idx, leaf_img):
    x_scaled = x / 127.5 - 1.0                        # same rescaling as inside the model
    with tf.GradientTape() as tape:
        feature_maps = base_model(x_scaled, training=False)   # 7 x 7 x 1280
        tape.watch(feature_maps)
        logits = output_layer(pool_layer(feature_maps))
        score = logits[:, class_idx]

    grads = tape.gradient(score, feature_maps)
    weights = tf.reduce_mean(grads, axis=(0, 1, 2))
    cam = tf.reduce_sum(feature_maps[0] * weights, axis=-1)
    cam = tf.nn.relu(cam).numpy()
    cam = cam / (cam.max() + 1e-8)

    cam_img = Image.fromarray(np.uint8(cam * 255)).resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
    colored = matplotlib.colormaps["jet"](np.array(cam_img) / 255.0)[..., :3]
    heat = Image.fromarray(np.uint8(colored * 255))
    return Image.blend(leaf_img, heat, alpha=0.45)


# 3. Prediction: what the button runs
def analyze(image):
    if image is None:
        return "Please upload a leaf photo first.", None, None

    leaf = image.convert("RGB").resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
    x = np.expand_dims(np.array(leaf, dtype=np.float32), axis=0)   # (1, 224, 224, 3)

    logits = model(x, training=False)
    probs = tf.nn.softmax(logits[0]).numpy()
    top = int(np.argmax(probs))
    confidence = float(probs[top])

    plant, _, condition = class_names[top].partition("___")
    healthy = "healthy" in condition.lower()
    result = (
        f"### {'Healthy' if healthy else 'Disease detected'}\n"
        f"**Plant:** {plant.replace('_', ' ')}  \n"
        f"**Condition:** {condition.replace('_', ' ')}  \n"
        f"**Confidence:** {confidence * 100:.1f}%"
    )
    if confidence < 0.5:
        result += ("\n\n**The model isn't sure.** Try a close-up of one leaf "
                   "on a plain background, in good light.")

    scores = {pretty(name): float(p) for name, p in zip(class_names, probs)}
    heatmap = make_heatmap(x, top, leaf)
    return result, scores, heatmap


# 4. Training chart (my real results from Colab)
def training_chart():
    epochs = [1, 2, 3, 4, 5]
    train = [86.07, 93.05, 93.85, 94.38, 94.73]
    val = [93.33, 94.13, 94.81, 95.11, 94.62]
    fig, ax = plt.subplots(figsize=(5, 3))
    ax.plot(epochs, train, marker="o", label="Training")
    ax.plot(epochs, val, marker="o", label="Validation")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy (%)")
    ax.set_xticks(epochs)
    ax.set_title("Training progress")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


# 5. Page layout
with gr.Blocks() as demo:
    gr.Markdown(
        "# 🌿 Plant Disease Detector\n"
        "Upload a photo of a leaf. A CNN (MobileNetV2 + transfer learning, built with "
        "TensorFlow/Keras) identifies **38 classes** across **14 plants** and shows "
        "**where it looked** to decide."
    )

    with gr.Row():
        with gr.Column():
            image_in = gr.Image(type="pil", label="Leaf photo")
            analyze_btn = gr.Button("Analyze leaf", variant="primary")
        with gr.Column():
            result_out = gr.Markdown("Your result will appear here.")
            scores_out = gr.Label(num_top_classes=5, label="Top 5 predictions")

    with gr.Row():
        heatmap_out = gr.Image(label="Where the model looked (red = most important)")
        gr.Plot(value=training_chart(), label="How the model learned")

    gr.Markdown(
        "**94.62% accuracy** on 10,861 held-out images (PlantVillage dataset, 54,305 images).  \n"
        "Trained on clean lab photos, so real field photos may be less accurate. "
        "This is a learning project, not a replacement for an expert."
    )

    analyze_btn.click(analyze, inputs=image_in, outputs=[result_out, scores_out, heatmap_out])

demo.launch(theme=gr.themes.Soft(primary_hue="green"))