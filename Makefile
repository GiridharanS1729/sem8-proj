.PHONY: test download-models train build-proposed build-resnet101 compare help

help:
	@echo Available commands:
	@echo   make train          - Train the baseline models
	@echo   make build-proposed - Build the proposed custom architecture
	@echo   make build-resnet101- Build the ResNet101 improved architecture
	@echo   make compare        - Evaluate and compare all models
	@echo   make test txt "..." - Run prediction on text input
	@echo   make test img "..." - Run prediction on an image
	@echo   make ttxt- Run prediction on default sample text 
	@echo   make timg- Run prediction on default sample image
	@echo   make download-models- Download highly accurate pre-trained models

# MAGIC TRICK: We extract everything after 'make test' and treat it as arguments
# This intercepts `make test txt "some text"`
# If first parameter is test:
ifeq (test,$(firstword $(MAKECMDGOALS)))
  # get all subsequent words (arguments)
  TEST_ARGS := $(wordlist 2,$(words $(MAKECMDGOALS)),$(MAKECMDGOALS))
  # turn arguments into empty targets so make doesn't error out saying "No rule to make target 'txt'"
  $(eval $(TEST_ARGS):;@:)
endif

test:
	python app.py test $(TEST_ARGS)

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
