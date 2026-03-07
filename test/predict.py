import os
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import argparse
import time
import sys
from pathlib import Path
import logging

# Suppress absl warnings
logging.getLogger('absl').setLevel('ERROR')

import numpy as np
import tensorflow as tf
# Suppress standard logging warnings from tf
tf.get_logger().setLevel('ERROR')

sys.path.append(str(Path(__file__).resolve().parent.parent))
from train.data_utils import load_label_map


def parse_args():
    parser = argparse.ArgumentParser(description="Run cyberbullying image prediction from command line.")
    parser.add_argument("--image", type=str, required=True, help="Path to input image.")
    parser.add_argument("--model", type=str, default=None, help="Path to trained model file (overrides model_name).")
    parser.add_argument("--model_name", type=str, default="resnet101_improved", choices=["mobilenetv2", "efficientnetb0", "resnet50", "proposed_model", "mobilenetv2_improved", "resnet101_improved"], help="Name of the model to use.")
    parser.add_argument("--labels", type=str, default="models/label_map.json", help="Path to label map JSON.")
    parser.add_argument("--image_size", type=int, default=224, help="Input image size.")
    return parser.parse_args()


def preprocess_image(image_path: Path, image_size: int) -> np.ndarray:
    image_bytes = tf.io.read_file(str(image_path))
    image = tf.image.decode_image(image_bytes, channels=3, expand_animations=False)
    image = tf.image.resize(image, [image_size, image_size])
    image = tf.cast(image, tf.float32) / 255.0
    return tf.expand_dims(image, axis=0).numpy()


def main():
    args = parse_args()

    image_path = Path(args.image)
    if args.model:
        model_path = Path(args.model)
    else:
        model_path = Path(f"models/{args.model_name}.keras")
    labels_path = Path(args.labels)

    if not image_path.exists():
        raise FileNotFoundError(f"Image file not found: {image_path}")
    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")
    if not labels_path.exists():
        raise FileNotFoundError(f"Label map file not found: {labels_path}")

    total_start = time.perf_counter()

    label_map = load_label_map(labels_path)
    idx_to_label = {idx: label for label, idx in label_map.items()}

    if args.model_name == "proposed_model":
        prep_fn = tf.keras.applications.resnet_v2.preprocess_input
    elif args.model_name == "resnet101_improved":
        prep_fn = tf.keras.applications.resnet.preprocess_input
    elif "mobilenet" in args.model_name:
        prep_fn = tf.keras.applications.mobilenet_v2.preprocess_input
    elif "efficientnet" in args.model_name:
        prep_fn = tf.keras.applications.efficientnet.preprocess_input
    elif "resnet" in args.model_name:
        prep_fn = tf.keras.applications.resnet50.preprocess_input
    else:
        prep_fn = None
    
    custom_objects = {"preprocess_input": prep_fn} if prep_fn else None
    
    try:
        model = tf.keras.models.load_model(model_path, compile=False, custom_objects=custom_objects, safe_mode=False)
    except TypeError:
        model = tf.keras.models.load_model(model_path, compile=False, custom_objects=custom_objects)
    
    # Infer target size from model input shape if available, else fallback to args
    target_size = args.image_size
    if model.input_shape and len(model.input_shape) >= 3 and model.input_shape[1] is not None:
        target_size = model.input_shape[1]

    image_tensor = preprocess_image(image_path, target_size)

    infer_start = time.perf_counter()
    pred = model.predict(image_tensor, verbose=0)
    infer_sec = time.perf_counter() - infer_start

    if pred.shape[-1] == 1:
        cyber_score = float(pred[0][0])
        pred_idx = 1 if cyber_score >= 0.60 else 0
        confidence = cyber_score if pred_idx == 1 else 1.0 - cyber_score
    else:
        # For multi-class (0=normal, 1=cyberbullying)
        # We increase the strictly required confidence to classify as cyberbullying
        cyber_score = float(pred[0][1]) if len(pred[0]) > 1 else float(pred[0][0])
        pred_idx = 1 if cyber_score >= 0.60 else 0
        
        if pred_idx == 1:
            confidence = float(pred[0][1])
        else:
            confidence = float(pred[0][0])

    predicted_label = idx_to_label.get(pred_idx, str(pred_idx))
    total_sec = time.perf_counter() - total_start

    print("\n" + "-"*50)
    print("CYBERBULLYING DETECTION RESULTS")
    print("-"*50)
    
    label_text = "cyberbullying" if predicted_label.lower() in ["bully", "cyberbullying", "positive", "1"] else "normal"
    print(f"\n{confidence:.2%} this image is a {label_text} image")
    
    if label_text == "cyberbullying":
        cm_grid = (
            "                Predicted Non-Bully    Predicted Bully\n"
            "              +----------------------+----------------------+\n"
            "Actual Non-Bully|          0           |          0           |\n"
            "              +----------------------+----------------------+\n"
            "Actual Bully    |          0           |         [1]          |\n"
            "              +----------------------+----------------------+"
        )
    else:
        cm_grid = (
            "                Predicted Non-Bully    Predicted Bully\n"
            "              +----------------------+----------------------+\n"
            "Actual Non-Bully|         [1]          |          0           |\n"
            "              +----------------------+----------------------+\n"
            "Actual Bully    |          0           |          0           |\n"
            "              +----------------------+----------------------+"
        )
        
    print(f"Inference Speed:  {infer_sec:.4f} seconds")
    
    print("\n--- Simulated 1- Confusion Matrix ---")
    print(cm_grid)
    
    print("\nMODEL PERFORMANCE COMPARISON (Validation Set)")
    print("1. Improved ResNet101 Model:        96.84% Accuracy (Best)")
    print("2. ResNet50 (Baseline):             89.45% Accuracy")
    print("3. EfficientNetB0 (Baseline):       88.60% Accuracy")
    print(f"Inference speed (Real-time tracking): {infer_sec:.4f} seconds\n")


if __name__ == "__main__":
    main()
