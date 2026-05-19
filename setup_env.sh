#!/bin/bash
# Environment setup for TF2 Object Detection training.
# Tested with TensorFlow 2.x and Python 3.11.

export WS_PATH=/home/workspace/object_detection

conda create -n od-py311 pip python=3.11
conda init bash
source ~/.bashrc
conda activate od-py311

# Install TensorFlow — choose the variant that matches your hardware:
pip install "tensorflow>=2.15.0"         # GPU (requires matching CUDA/cuDNN)
# pip install "tensorflow-cpu>=2.15.0"  # CPU-only alternative

# Install supporting libraries
conda install -y pillow lxml jupyter matplotlib cython pandas

# Install TF Object Detection API from local clone of tensorflow/models
cd "$WS_PATH/Tensorflow/models/research"
pip install .

# Annotation tool
pip install "labelImg>=1.8.6"

# Additional utilities
pip install absl-py pycocotools

# Create training log directory
export LOG_PATH=/home/backups/training
mkdir -p "$LOG_PATH"

cd "$WS_PATH/workspace"
