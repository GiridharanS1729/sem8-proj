import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.model_selection import train_test_split

IMAGE_KEYS = ["image", "image_path", "filepath", "file_name", "filename", "path", "img"]
LABEL_KEYS = ["label", "class", "target", "category", "is_cyberbullying"]


def _first_existing_key(record: Dict, keys: List[str]) -> Optional[str]:
    for key in keys:
        if key in record:
            return key
    return None


def _normalize_label(value):
    if isinstance(value, bool):
        return str(int(value))
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    text = str(value).strip()
    lowered = text.lower()
    if lowered in {"true", "yes", "cyberbullying", "bullying", "positive"}:
        return "1"
    if lowered in {"false", "no", "non-cyberbullying", "not bullying", "negative"}:
        return "0"
    return text


def load_jsonl_records(jsonl_path: Path, images_dir: Path) -> pd.DataFrame:
    rows = []
    jsonl_path = Path(jsonl_path)
    images_dir = Path(images_dir)

    with jsonl_path.open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            image_key = _first_existing_key(record, IMAGE_KEYS)
            label_key = _first_existing_key(record, LABEL_KEYS)
            if image_key is None or label_key is None:
                continue

            rel_path = Path(str(record[image_key]))
            candidate_paths = [
                images_dir / rel_path,
                images_dir / rel_path.name,
                jsonl_path.parent / rel_path,
                rel_path,
            ]
            image_path = None
            for candidate in candidate_paths:
                if candidate.exists():
                    image_path = candidate.resolve()
                    break
            if image_path is None:
                continue

            label = _normalize_label(record[label_key])
            rows.append({"image_path": str(image_path), "label": label, "line_no": idx})

    if not rows:
        raise ValueError("No valid records found. Check JSONL keys and image paths.")

    df = pd.DataFrame(rows).drop_duplicates(subset=["image_path"])
    return df


def create_label_mapping(labels: List[str]) -> Dict[str, int]:
    classes = sorted(set(labels))
    return {label: idx for idx, label in enumerate(classes)}


def split_dataframe(
    df: pd.DataFrame,
    seed: int = 42,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if not np.isclose(train_ratio + val_ratio + test_ratio, 1.0):
        raise ValueError("Split ratios must sum to 1.0")

    stratify_labels = df["label"] if df["label"].nunique() > 1 else None
    try:
        train_df, temp_df = train_test_split(
            df,
            test_size=(1 - train_ratio),
            random_state=seed,
            stratify=stratify_labels,
        )
    except ValueError:
        train_df, temp_df = train_test_split(
            df,
            test_size=(1 - train_ratio),
            random_state=seed,
            stratify=None,
        )

    rel_test_ratio = test_ratio / (val_ratio + test_ratio)
    stratify_temp = temp_df["label"] if temp_df["label"].nunique() > 1 else None
    try:
        val_df, test_df = train_test_split(
            temp_df,
            test_size=rel_test_ratio,
            random_state=seed,
            stratify=stratify_temp,
        )
    except ValueError:
        val_df, test_df = train_test_split(
            temp_df,
            test_size=rel_test_ratio,
            random_state=seed,
            stratify=None,
        )

    return train_df.reset_index(drop=True), val_df.reset_index(drop=True), test_df.reset_index(drop=True)


def save_split_file(train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame, out_path: Path) -> None:
    train = train_df.copy()
    val = val_df.copy()
    test = test_df.copy()
    train["split"] = "train"
    val["split"] = "val"
    test["split"] = "test"
    merged = pd.concat([train, val, test], ignore_index=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(out_path, index=False)


def load_split_file(split_csv: Path) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    df = pd.read_csv(split_csv)
    train_df = df[df["split"] == "train"].drop(columns=["split"]).reset_index(drop=True)
    val_df = df[df["split"] == "val"].drop(columns=["split"]).reset_index(drop=True)
    test_df = df[df["split"] == "test"].drop(columns=["split"]).reset_index(drop=True)
    return train_df, val_df, test_df


def _decode_and_resize(path, label, image_size):
    image_bytes = tf.io.read_file(path)
    image = tf.image.decode_image(image_bytes, channels=3, expand_animations=False)
    image = tf.image.resize(image, [image_size, image_size])
    image = tf.cast(image, tf.float32) / 255.0
    return image, label


def make_tf_dataset(
    df: pd.DataFrame,
    label_map: Dict[str, int],
    image_size: int = 256,
    batch_size: int = 32,
    shuffle: bool = False,
) -> tf.data.Dataset:
    str_label_map = {str(k): v for k, v in label_map.items()}
    labels = df["label"].astype(str).map(str_label_map).astype(np.int32).values
    paths = df["image_path"].astype(str).values

    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    if shuffle:
        ds = ds.shuffle(buffer_size=len(df), reshuffle_each_iteration=True)

    ds = ds.map(
        lambda p, y: _decode_and_resize(p, y, image_size),
        num_parallel_calls=tf.data.AUTOTUNE,
    )
    ds = ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    return ds


def save_label_map(label_map: Dict[str, int], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(label_map, f, indent=2)


def load_label_map(path: Path) -> Dict[str, int]:
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)
