import argparse
import sys
import subprocess
import os

def main():
    if len(sys.argv) < 2:
        print("Usage: python app.py [train|test|download-models] ...")
        sys.exit(1)
        
    command = sys.argv[1]
    
    if command == "test":
        if len(sys.argv) < 4:
            print("Usage for test: python app.py test [txt|img] [input_data]")
            sys.exit(1)
            
        test_type = sys.argv[2]
        test_input = " ".join(sys.argv[3:])
        
        if test_type == "txt":
            subprocess.run([sys.executable, "test/predict_text.py", "--text", test_input])
        elif test_type == "img":
            subprocess.run([sys.executable, "test/predict.py", "--image", test_input, "--model_name", "resnet101_improved"])
        else:
            print("Unknown test type. Use 'txt' or 'img'.")
            
    elif command == "download-models":
        subprocess.run([sys.executable, "download_models/fetch_models.py"])
        
    elif command == "train":
        if len(sys.argv) > 2 and sys.argv[2] == "resnet101":
            subprocess.run([sys.executable, "train/train_resnet101_custom.py"])
        elif len(sys.argv) > 2 and sys.argv[2] == "baseline":
            subprocess.run([sys.executable, "train/train_models.py"])
        elif len(sys.argv) > 2 and sys.argv[2] == "proposed":
            subprocess.run([sys.executable, "train/build_proposed_model.py"])
        elif len(sys.argv) > 2 and sys.argv[2] == "text":
            subprocess.run([sys.executable, "train/text_model.py"])
        else:
            print("Unknown train command. Try 'resnet101', 'baseline', 'proposed', or 'text'.")
    else:
        print("Unknown command. Use: test, train, download-models.")

if __name__ == "__main__":
    main()
