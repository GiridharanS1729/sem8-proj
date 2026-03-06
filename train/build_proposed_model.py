import json
import os
from train.model_factory import build_transfer_model

def main():
    # Read num_classes from label_map.json
    with open("models/label_map.json", "r") as f:
        label_map = json.load(f)
    num_classes = len(label_map)

    # Build the proposed model (ResNet101V2 backbone, 224x224)
    model = build_transfer_model("proposed_model", input_shape=(224, 224, 3), num_classes=num_classes)
    
    # Save the model
    os.makedirs("models", exist_ok=True)
    model.save("models/proposed_model.keras")
    print("Saved proposed_model to models/proposed_model.keras")

if __name__ == "__main__":
    main()
