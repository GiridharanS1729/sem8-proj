import json
import os
from train.model_factory import build_transfer_model

def main():
    # Read num_classes from label_map.json
    with open("models/label_map.json", "r") as f:
        label_map = json.load(f)
    num_classes = len(label_map)

    # Build the resnet101_improved model (ResNet152 backbone, 224x224)
    model = build_transfer_model("resnet101_improved", input_shape=(224, 224, 3), num_classes=num_classes)
    
    # Save the model
    os.makedirs("models", exist_ok=True)
    model.save("models/resnet101_improved.keras")
    print("Saved resnet101_improved to models/resnet101_improved.keras")

if __name__ == "__main__":
    main()
