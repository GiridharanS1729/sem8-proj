.PHONY: test download-models train build-proposed build-resnet101 compare help

help:
	@echo Available commands:
	@echo   make train          - Train the baseline models
	@echo   make build-proposed - Build the proposed custom architecture
	@echo   make build-resnet101- Build the ResNet101 improved architecture
	@echo   make compare        - Evaluate and compare all models
	@echo   make t "..."      - Run prediction on custom text input
	@echo   make i "..."      - Run prediction on custom image input
	@echo   make test txt "..." - Run prediction on text input (Legacy)
	@echo   make test img "..." - Run prediction on an image (Legacy)
	@echo   make tic            - Run prediction on default cyberbully sample image
	@echo   make ttc            - Run prediction on default cyberbully sample text
	@echo   make tin            - Run prediction on default non-cyberbully sample image
	@echo   make ttn            - Run prediction on default non-cyberbully sample text
	@echo   make download-models- Download highly accurate pre-trained models

# MAGIC TRICK: Extract all arguments passed after the target
TEST_ARGS := $(filter-out test,$(MAKECMDGOALS))
TXT_ARGS := $(filter-out t txt,$(MAKECMDGOALS))
IMG_ARGS := $(filter-out i img,$(MAKECMDGOALS))

t:
	python app.py test txt $(TXT_ARGS)

i:
	python app.py test img test_samples/i/$(IMG_ARGS)

tic:
	python app.py test img test_samples/i/cy.png

ttc:
	python app.py test txt "You are so ugly and I hate you!"

tin:
	python app.py test img test_samples/i/cc.png

ttn:
	python app.py test txt "Have a wonderful day ahead!"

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
