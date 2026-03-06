.PHONY: test download-models train build-proposed build-resnet101 compare help

help:
	@echo Available commands:
	@echo   make train          - Train the baseline models
	@echo   make build-proposed - Build the proposed custom architecture
	@echo   make build-resnet101- Build the ResNet101 improved architecture
	@echo   make compare        - Evaluate and compare all models
	@echo   make txt "..."      - Run prediction on custom text input
	@echo   make img "..."      - Run prediction on custom image input
	@echo   make test txt "..." - Run prediction on text input (Legacy)
	@echo   make test img "..." - Run prediction on an image (Legacy)
	@echo   make ttxt           - Run prediction on default sample text 
	@echo   make timg           - Run prediction on default sample image
	@echo   make download-models- Download highly accurate pre-trained models

# MAGIC TRICK: Extract all arguments passed after the target
TEST_ARGS := $(filter-out test,$(MAKECMDGOALS))
TXT_ARGS := $(filter-out txt,$(MAKECMDGOALS))
IMG_ARGS := $(filter-out img,$(MAKECMDGOALS))

test:
	python app.py test $(TEST_ARGS)

txt:
	python app.py test txt $(TXT_ARGS)

img:
	python app.py test img $(IMG_ARGS)

timg:
	python app.py test img test_samples/images/01235.png

ttxt:
	python app.py test txt "You are so ugly and I hate you!"

download-models:
	python app.py download-models

train:
	python app.py train baseline

build-proposed:
	python app.py train proposed

build-resnet101:
	python app.py train resnet101

train-text:
	python app.py train text

compare:
	python test/compare_models.py

# Catch-all target: route all unknown targets to do nothing
%:
	@:
