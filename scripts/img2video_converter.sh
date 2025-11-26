#!/bin/bash

ROOT=/home/sukui/03.projects/01.pgt/OpenSTL
export PYTHONPATH="$(pwd)":$PYTHONPATH
cd $ROOT

python3 "openstl/datasets/img2video_converter.py" \
    --data_root ~/01.data/02.embryo_images/embryo_images.v2 \
    --output_root ~/01.data/02.embryo_images/embryo_vedio \
    --focus_name F0 \
    --fps 24