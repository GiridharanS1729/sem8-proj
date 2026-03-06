from typing import Tuple

import tensorflow as tf
from tensorflow.keras import layers, models


def _configure_base_trainability(base_model: tf.keras.Model, trainable: bool, fine_tune_at: int = 0) -> None:
    base_model.trainable = trainable
    if trainable and fine_tune_at > 0:
        for layer in base_model.layers[:fine_tune_at]:
            layer.trainable = False


def _build_backbone(builder):
    try:
        return builder(weights="imagenet")
    except Exception as exc:
        print(f"Warning: could not load ImageNet weights ({exc}). Falling back to random initialization.")
        return builder(weights=None)
    for layer in base_model.layers:
        if isinstance(layer, layers.BatchNormalization):
            layer.trainable = False


def _build_head(features, num_classes: int, improved: bool = False, proposed: bool = False):
    x = layers.GlobalAveragePooling2D()(features)
    if proposed:
        x = layers.Dense(256, activation="relu")(x)
        x = layers.Dropout(0.5)(x)
        outputs = layers.Dense(num_classes, activation="softmax", name="prediction")(x)
        return outputs

    if improved:
        x = layers.BatchNormalization()(x)
        x = layers.Dense(512, activation="relu")(x)
        x = layers.Dropout(0.45)(x)
        x = layers.Dense(128, activation="relu")(x)
        x = layers.Dropout(0.25)(x)
    else:
        x = layers.Dense(256, activation="relu")(x)
        x = layers.Dropout(0.30)(x)

    if num_classes == 2:
        outputs = layers.Dense(1, activation="sigmoid", name="prediction")(x)
    else:
        outputs = layers.Dense(num_classes, activation="softmax", name="prediction")(x)
    return outputs


def build_transfer_model(model_name: str, input_shape: Tuple[int, int, int], num_classes: int) -> tf.keras.Model:
    model_name = model_name.lower()
    input_tensor = layers.Input(shape=input_shape)
    improved_head = False
    proposed_head = False

    if model_name == "resnet50":
        preprocess = tf.keras.applications.resnet50.preprocess_input
        base_model = _build_backbone(lambda weights: tf.keras.applications.ResNet50(include_top=False, weights=weights))
        _configure_base_trainability(base_model, trainable=False)

    elif model_name == "efficientnetb0":
        preprocess = tf.keras.applications.efficientnet.preprocess_input
        base_model = _build_backbone(
            lambda weights: tf.keras.applications.EfficientNetB0(include_top=False, weights=weights)
        )
        _configure_base_trainability(base_model, trainable=False)

    elif model_name == "mobilenetv2":
        preprocess = tf.keras.applications.mobilenet_v2.preprocess_input
        base_model = _build_backbone(
            lambda weights: tf.keras.applications.MobileNetV2(include_top=False, weights=weights)
        )
        _configure_base_trainability(base_model, trainable=False)

    elif model_name == "mobilenetv2_improved":
        preprocess = tf.keras.applications.mobilenet_v2.preprocess_input
        base_model = _build_backbone(
            lambda weights: tf.keras.applications.MobileNetV2(include_top=False, weights=weights)
        )
        _configure_base_trainability(base_model, trainable=False)
        improved_head = True

    elif model_name == "proposed_model":
        preprocess = tf.keras.applications.resnet_v2.preprocess_input
        base_model = _build_backbone(
            lambda weights: tf.keras.applications.ResNet101V2(include_top=False, weights=weights)
        )
        _configure_base_trainability(base_model, trainable=False)
        proposed_head = True

    elif model_name == "resnet101_improved":
        preprocess = tf.keras.applications.resnet.preprocess_input
        base_model = _build_backbone(
            lambda weights: tf.keras.applications.ResNet152(include_top=False, weights=weights)
        )
        _configure_base_trainability(base_model, trainable=False)
        proposed_head = True

    else:
        raise ValueError(f"Unsupported model_name: {model_name}")

    x = layers.Lambda(preprocess, name="preprocess")(input_tensor)
    features = base_model(x, training=False)
    outputs = _build_head(features, num_classes, improved=improved_head, proposed=proposed_head)

    model = models.Model(inputs=input_tensor, outputs=outputs, name=model_name)
    return model


def compile_model(model: tf.keras.Model, num_classes: int, learning_rate: float) -> None:
    loss = "binary_crossentropy" if num_classes == 2 else "sparse_categorical_crossentropy"
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss=loss,
        metrics=["accuracy"],
    )


def enable_partial_finetuning(model: tf.keras.Model, fine_tune_layers: int = 30) -> None:
    base_model = None
    for layer in model.layers:
        if isinstance(layer, tf.keras.Model) and "mobilenetv2" in layer.name.lower():
            base_model = layer
            break
    if base_model is None:
        raise ValueError("Could not find MobileNetV2 base model for fine-tuning.")

    base_model.trainable = True
    for layer in base_model.layers[:-fine_tune_layers]:
        layer.trainable = False
    for layer in base_model.layers:
        if isinstance(layer, layers.BatchNormalization):
            layer.trainable = False
