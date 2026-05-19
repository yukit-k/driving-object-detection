"""
Generate TFRecord files from a CSV annotations file.

Usage:
# Create train data:
python generate_tfrecord_v1.py \
    --csv_input=annotations/train_labels.csv \
    --output_path=annotations/train.record \
    --img_path=images/train \
    --label_map=annotations/label_map.pbtxt

# Create test data:
python generate_tfrecord_v1.py \
    --csv_input=annotations/test_labels.csv \
    --output_path=annotations/test.record \
    --img_path=images/test \
    --label_map=annotations/label_map.pbtxt
"""

import os
import io
import argparse

import pandas as pd
import tensorflow as tf
from PIL import Image
from collections import namedtuple
from object_detection.utils import dataset_util, label_map_util


def parse_args():
    parser = argparse.ArgumentParser(description="CSV-to-TFRecord converter")
    parser.add_argument("--csv_input", required=True,
                        help="Path to the CSV input")
    parser.add_argument("--output_path", required=True,
                        help="Path to output TFRecord")
    parser.add_argument("--label_map", required=True,
                        help="Path to the label_map.pbtxt file")
    parser.add_argument("--img_path", required=True,
                        help="Path to images directory")
    return parser.parse_args()


def split(df, group):
    data = namedtuple("data", ["filename", "object"])
    gb = df.groupby(group)
    return [
        data(filename, gb.get_group(x))
        for filename, x in zip(gb.groups.keys(), gb.groups)
    ]


def create_tf_example(group, path, label_map):
    with open(os.path.join(path, group.filename), "rb") as fid:
        encoded_jpg = fid.read()
    encoded_jpg_io = io.BytesIO(encoded_jpg)
    image = Image.open(encoded_jpg_io)
    width, height = image.size

    filename = group.filename.encode("utf8")
    image_format = b"jpg"
    xmins, xmaxs, ymins, ymaxs = [], [], [], []
    classes_text, classes = [], []

    for _, row in group.object.iterrows():
        xmins.append(row["xmin"] / width)
        xmaxs.append(row["xmax"] / width)
        ymins.append(row["ymin"] / height)
        ymaxs.append(row["ymax"] / height)
        classes_text.append(row["class"].encode("utf8"))
        class_index = label_map.get(row["class"])
        assert class_index is not None, \
            "class label: `{}` not found in label_map: {}".format(row["class"], label_map)
        classes.append(class_index)

    tf_example = tf.train.Example(
        features=tf.train.Features(
            feature={
                "image/height": dataset_util.int64_feature(height),
                "image/width": dataset_util.int64_feature(width),
                "image/filename": dataset_util.bytes_feature(filename),
                "image/source_id": dataset_util.bytes_feature(filename),
                "image/encoded": dataset_util.bytes_feature(encoded_jpg),
                "image/format": dataset_util.bytes_feature(image_format),
                "image/object/bbox/xmin": dataset_util.float_list_feature(xmins),
                "image/object/bbox/xmax": dataset_util.float_list_feature(xmaxs),
                "image/object/bbox/ymin": dataset_util.float_list_feature(ymins),
                "image/object/bbox/ymax": dataset_util.float_list_feature(ymaxs),
                "image/object/class/text": dataset_util.bytes_list_feature(classes_text),
                "image/object/class/label": dataset_util.int64_list_feature(classes),
            }
        )
    )
    return tf_example


def main():
    args = parse_args()

    label_map_proto = label_map_util.load_labelmap(args.label_map)
    categories = label_map_util.convert_label_map_to_categories(
        label_map_proto, max_num_classes=90, use_display_name=True
    )
    category_index = label_map_util.create_category_index(categories)
    label_map = {v["name"]: v["id"] for v in category_index.values()}

    examples = pd.read_csv(args.csv_input)
    grouped = split(examples, "filename")

    writer = tf.io.TFRecordWriter(args.output_path)
    for group in grouped:
        tf_example = create_tf_example(group, args.img_path, label_map)
        writer.write(tf_example.SerializeToString())
    writer.close()

    print("Successfully created the TFRecords: {}".format(
        os.path.abspath(args.output_path)))


if __name__ == "__main__":
    main()
