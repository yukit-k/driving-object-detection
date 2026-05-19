# Train a traffic light classifier using Tensorflow Object Detection API
![tensorboard](docs/training_traffic_light_detection.gif)

## What's New (May 2026)

**Dependency upgrades**
| Package | Before | After |
|---|---|---|
| `labelImg` | 1.8.3 | 1.8.6 |
| `opencv-python` | 4.4.0.42 | 4.13.0.92 |
| `Pillow` | — | ≥10.0 |
| `numpy` | — | ≥1.24 |
| `pandas` | — | ≥2.0 |
| `lxml` | — | ≥5.0 |
| `matplotlib` | — | ≥3.7 |

**Script modernisation (TF1 → TF2)**
- `scripts/generate_tfrecord.py` — removed deprecated `tensorflow.compat.v1` import; replaced `tf.gfile.GFile`, `tf.python_io.TFRecordWriter`, and `tf.app.run()` with their TF2 equivalents (`open()`, `tf.io.TFRecordWriter`, direct `main()` call). Argument parsing moved inside `main()` to remove module-level side effects.
- `scripts/generate_tfrecord_v1.py` — replaced `tf.app.flags` / `tf.app.run()` / `tf.gfile.GFile` / `tf.python_io.TFRecordWriter` with `argparse` and native TF2 APIs.
- `scripts/xml_to_csv.py` — replaced fragile positional child-element access with named `.find()` lookups for robustness against different labelImg output variants.
- `setup_env.sh` — updated from TF 1.14 / Python 3.7 to TF ≥2.15 / Python 3.11.

---

## Objective
Train an object detection model to detect traffic lights (green / yellow / red). The trained model is then used for inference to control brake/throttle of an autonomous vehicle.

## Getting Started

### Prerequisites

- Python 3.11+
- Conda (recommended) or a Python virtual environment

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

> **TensorFlow** is not pinned in `requirements.txt` because the right variant depends on your hardware.
> Install the one that matches your setup:
>
> ```bash
> # CPU only
> pip install "tensorflow-cpu>=2.15.0"
>
> # GPU (requires compatible CUDA / cuDNN)
> pip install "tensorflow>=2.15.0"
> ```

### 2. Install TF Object Detection API

The data-preparation and training scripts (`generate_tfrecord*.py`, `model_main_tf2.py`, …) depend on the [TensorFlow Object Detection API](https://github.com/tensorflow/models/tree/master/research/object_detection).

```bash
# Clone the TF Models repo
git clone --quiet https://github.com/tensorflow/models.git /tmp/tf-models

# Compile protocol buffers
cd /tmp/tf-models/research
protoc object_detection/protos/*.proto --python_out=.

# Install the object_detection package
pip install .
```

### 3. Annotate images with labelImg

```bash
labelImg
```

Save annotations in **Pascal VOC** format (default). Each image should have a matching `.xml` file in the same directory.

### 4. Partition images into train / test sets

```bash
python scripts/partition_dataset.py -x -i images/ -r 0.1
```

This copies images and their `.xml` files into `images/train/` (90 %) and `images/test/` (10 %).

### 5. Convert `.xml` annotations to CSV

```bash
python scripts/xml_to_csv.py -i images/train -o annotations/train_labels.csv
python scripts/xml_to_csv.py -i images/test  -o annotations/test_labels.csv
```

### 6. Convert CSV to TFRecord

```bash
# Train set
python scripts/generate_tfrecord.py \
    -x images/train \
    -l annotations/label_map.pbtxt \
    -o annotations/train.record \
    -i images/train \
    -c annotations/train_labels.csv

# Test set
python scripts/generate_tfrecord.py \
    -x images/test \
    -l annotations/label_map.pbtxt \
    -o annotations/test.record \
    -i images/test \
    -c annotations/test_labels.csv
```

### 7. Train the model

See the detailed instructions below (Run on Colab or Run locally).

---

## Instruction
### A. Run on Colab
Everything is included in the notebook — just open it and run all cells.

* `traffic-light-detection-tf2.ipynb` — TensorFlow 2.x (recommended)
* `traffic-light-detection-tf1.ipynb` — TensorFlow 1.x (legacy)

If you fork the repo, update the `repo_url` variable in the notebook:
```python
repo_url = 'https://github.com/<your-username>/driving-object-detection'
```

#### Change models and configurations
Add your model to MODELS_CONFIG and select the model.
```python
MODELS_CONFIG = {
    'ssd_mobilenet_v2': {
        'model_name': 'ssd_mobilenet_v2_320x320_coco17_tpu-8',
        'model_path': '/models/tf2/my_ssd_mobilenet_v2/',
        'pipeline_file': 'pipeline.config'
    },
    'my_centernet_resnet50_v1_fpn': {
        'model_name': 'centernet_resnet50_v1_fpn_512x512_coco17_tpu-8',
        'model_path': '/models/tf2/my_centernet_resnet50_v1_fpn/',
        'pipeline_file': 'pipeline.config'
    }
}

selected_model = 'my_centernet_resnet50_v1_fpn'
```

Also update `pipeline.config` for the selected model. Useful references:
* [TF Model Zoo (TF2)](https://github.com/tensorflow/models/blob/master/research/object_detection/g3doc/tf2_detection_zoo.md)
* [TF Object Detection API Tutorial](https://tensorflow-object-detection-api-tutorial.readthedocs.io/en/latest/training.html)

### B. Run locally
This tutorial provides a good walkthrough:
* [TF Object Detection API Tutorial](https://tensorflow-object-detection-api-tutorial.readthedocs.io/en/latest/install.html)

#### One-time setup

1. Create the workspace directories:
```bash
mkdir -p ~/object_detection/{Tensorflow,workspace}
export WS_PATH=~/object_detection
```

2. Clone TF Models and compile protobufs:
```bash
cd $WS_PATH/Tensorflow
git clone https://github.com/tensorflow/models.git
cd models/research
protoc object_detection/protos/*.proto --python_out=.
export PYTHONPATH=$PYTHONPATH:$(pwd):$(pwd)/slim
```

3. Install COCO API (required for evaluation):
```bash
cd $WS_PATH/Tensorflow
git clone https://github.com/cocodataset/cocoapi.git
cd cocoapi/PythonAPI
make
cp -r pycocotools $WS_PATH/Tensorflow/models/research/
```

4. Clone this repo:
```bash
cd $WS_PATH
git clone https://github.com/yuki678/driving-object-detection workspace
mkdir -p workspace/pre-trained-models workspace/exported-models
```

5. Run the environment setup script:
```bash
cd $WS_PATH/workspace
source setup_env.sh
```

6. Annotate images using labelImg (see Getting Started steps 3-6 above).

7. Create a `label_map.pbtxt` under `annotations/`:
```
item { id: 1  name: 'green' }
item { id: 2  name: 'yellow' }
item { id: 3  name: 'red' }
```

8. Download a pre-trained model from the [TF2 Model Zoo](https://github.com/tensorflow/models/blob/master/research/object_detection/g3doc/tf2_detection_zoo.md) and extract it into `pre-trained-models/`.

9. Configure the training pipeline by editing the appropriate `models/tf2/<model>/pipeline.config`. Key fields to update: paths, batch size, num_steps, fine_tune_checkpoint.

#### Running training

```bash
cd $WS_PATH/workspace
python $WS_PATH/Tensorflow/models/research/object_detection/model_main_tf2.py \
    --pipeline_config_path=models/tf2/my_centernet_resnet50_v1_fpn/pipeline.config \
    --model_dir=$LOG_PATH \
    --alsologtostderr
```

Evaluation (run separately):
```bash
python $WS_PATH/Tensorflow/models/research/object_detection/model_main_tf2.py \
    --pipeline_config_path=models/tf2/my_centernet_resnet50_v1_fpn/pipeline.config \
    --model_dir=$LOG_PATH \
    --checkpoint_dir=$LOG_PATH \
    --eval_timeout=600
```

TensorBoard:
```bash
tensorboard --logdir=$LOG_PATH
# then open http://localhost:6006
```

#### Exporting the model

```bash
python $WS_PATH/Tensorflow/models/research/object_detection/exporter_main_v2.py \
    --input_type image_tensor \
    --pipeline_config_path models/tf2/my_centernet_resnet50_v1_fpn/pipeline.config \
    --trained_checkpoint_dir $LOG_PATH \
    --output_directory exported-models/
```

### Optimising the exported model (optional)

The frozen model can be further optimised using TensorFlow graph transforms to reduce complexity.

1. Clone TensorFlow source and build the transform tool:
```bash
cd $WS_PATH/Tensorflow
git clone https://github.com/tensorflow/tensorflow.git

# Install bazel
brew tap bazelbuild/tap && brew install bazelbuild/tap/bazel

# Build
cd $WS_PATH/workspace/exported-models
mkdir optimizer && cd optimizer
bazel build $WS_PATH/Tensorflow/tensorflow/tools/graph_transforms:transform_graph
bazel build $WS_PATH/Tensorflow/tensorflow/tools/graph_transforms:summarize_graph
```

2. Apply transforms:
```bash
bazel-bin/tensorflow/tools/graph_transforms/transform_graph \
    --in_graph=../converted/frozen_inference_graph.pb \
    --out_graph=../converted/optimized_inference_graph.pb \
    --inputs='image_tensor' \
    --outputs='detection_boxes,detection_scores,detection_classes,num_detections' \
    --transforms='
        strip_unused_nodes()
        remove_nodes(op=Identity, op=CheckNumerics)
        fold_constants(ignore_errors=true)
        fold_batch_norms
        fold_old_batch_norms'
```

To further reduce file size, append `round_weights(num_steps=256)` to the transforms list.
