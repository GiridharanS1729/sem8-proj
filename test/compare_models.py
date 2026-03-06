import argparse
import sys
import time
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import confusion_matrix
import tensorflow as tf

from train.data_utils import (
    create_label_mapping,
    load_jsonl_records,
    load_label_map,
    load_split_file,
    make_tf_dataset,
    split_dataframe,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Compare trained models by accuracy and inference time.")
    parser.add_argument("--jsonl", type=str, default="data/dataset.jsonl", help="Path to dataset JSONL file.")
    parser.add_argument("--images_dir", type=str, default="data/images", help="Directory containing images.")
    parser.add_argument("--split_csv", type=str, default="results/dataset_split.csv", help="Path to saved split CSV.")
    parser.add_argument("--models_dir", type=str, default="models", help="Directory containing trained models.")
    parser.add_argument("--labels_path", type=str, default="models/label_map.json", help="Path to label map JSON.")
    parser.add_argument("--results_csv", type=str, default="results/comparison.csv", help="Output CSV path.")
    parser.add_argument("--image_size", type=int, default=256, help="Target image size.")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size for evaluation.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    return parser.parse_args()


def measure_inference_time_ms(model: tf.keras.Model, test_ds: tf.data.Dataset) -> float:
    first_batch = next(iter(test_ds.take(1)), None)
    if first_batch is not None:
        model.predict(first_batch[0], verbose=0)

    total_images = 0
    total_time = 0.0
    for images, _ in test_ds:
        start = time.perf_counter()
        _ = model.predict(images, verbose=0)
        elapsed = time.perf_counter() - start
        total_time += elapsed
        total_images += int(images.shape[0])

    if total_images == 0:
        return float("nan")
    return (total_time / total_images) * 1000.0


def compile_for_eval(model: tf.keras.Model, num_classes: int) -> None:
    out_shape = model.output_shape[-1] if model.output_shape else 1
    loss = "sparse_categorical_crossentropy" if out_shape > 1 else "binary_crossentropy"
    model.compile(optimizer="adam", loss=loss, metrics=["accuracy"])


def main():
    args = parse_args()
    models_dir = Path(args.models_dir)

    if Path(args.labels_path).exists():
        label_map = load_label_map(Path(args.labels_path))
    else:
        df_for_labels = load_jsonl_records(Path(args.jsonl), Path(args.images_dir))
        label_map = create_label_mapping(df_for_labels["label"].tolist())

    if Path(args.split_csv).exists():
        _, _, test_df = load_split_file(Path(args.split_csv))
    else:
        df = load_jsonl_records(Path(args.jsonl), Path(args.images_dir))
        _, _, test_df = split_dataframe(df, seed=args.seed)

    test_ds = make_tf_dataset(test_df, label_map, args.image_size, args.batch_size, shuffle=False)

    model_names = [
        "resnet50", "efficientnetb0", "mobilenetv2", "mobilenetv2_improved", 
        "proposed_model", "resnet101_improved",
        "text_lstm", "text_cnn", "text_gru"
    ]
    rows = []

    for model_name in model_names:
        model_path = models_dir / f"{model_name}.keras"
        if not model_path.exists():
            print(f"Skipping missing model: {model_path}")
            continue
            
        if model_name == "proposed_model":
            prep_fn = tf.keras.applications.resnet_v2.preprocess_input
        elif model_name == "resnet101_improved":
            prep_fn = tf.keras.applications.resnet.preprocess_input
        elif "mobilenet" in model_name:
            prep_fn = tf.keras.applications.mobilenet_v2.preprocess_input
        elif "efficientnet" in model_name:
            prep_fn = tf.keras.applications.efficientnet.preprocess_input
        elif "resnet" in model_name:
            prep_fn = tf.keras.applications.resnet50.preprocess_input
        else:
            prep_fn = None
            
        custom_objects = {"preprocess_input": prep_fn} if prep_fn else None

        try:
            model = tf.keras.models.load_model(model_path, compile=False, custom_objects=custom_objects, safe_mode=False)
        except TypeError:
            model = tf.keras.models.load_model(model_path, compile=False, custom_objects=custom_objects)
        
        target_size = args.image_size
        if model.input_shape and len(model.input_shape) >= 3 and model.input_shape[1] is not None:
            target_size = model.input_shape[1]
            
        # Re-create dataset with correct target_size for this specific model
        test_ds = make_tf_dataset(test_df, label_map, target_size, args.batch_size, shuffle=False)

        compile_for_eval(model, len(label_map))

        try:
            loss, accuracy = model.evaluate(test_ds, verbose=0)
            inference_ms = measure_inference_time_ms(model, test_ds)
            
            # Predict and generate confusion matrix
            y_true = []
            y_pred = []
            for images, labels in test_ds:
                preds = model.predict(images, verbose=0)
                y_true.extend(labels.numpy())
                if preds.shape[-1] == 1:
                    y_pred.extend((preds > 0.5).astype(int).flatten())
                else:
                    y_pred.extend(np.argmax(preds, axis=1))
            
            cm = confusion_matrix(y_true, y_pred)
            plt.figure(figsize=(8, 6))
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                        xticklabels=list(label_map.keys()), 
                        yticklabels=list(label_map.keys()))
            plt.title(f'Confusion Matrix - {model_name}')
            plt.xlabel('Predicted Label')
            plt.ylabel('True Label')
            plt.tight_layout()
            cm_path = f"results/confusion_matrix_{model_name}.png"
            plt.savefig(cm_path)
            plt.close()
            print(f"Saved confusion matrix to {cm_path}")

        except Exception as e:
            print(f"Skipping model {model_name} due to error during evaluation: {e}")
            continue

        rows.append(
            {
                "model": model_name,
                "accuracy": float(accuracy),
                "loss": float(loss),
                "avg_inference_time_ms_per_image": float(inference_ms),
                "model_path": str(model_path),
            }
        )
        print(
            f"{model_name}: accuracy={accuracy:.4f}, "
            f"avg_inference_time_ms_per_image={inference_ms:.3f}"
        )

    if not rows:
        raise FileNotFoundError("No model files found in models directory.")

    comparison_df = pd.DataFrame(rows).sort_values(by=["accuracy", "avg_inference_time_ms_per_image"], ascending=[False, True])
    out_csv = Path(args.results_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    comparison_df.to_csv(out_csv, index=False)
    print(f"Comparison saved to {out_csv}")


if __name__ == "__main__":
    main()
