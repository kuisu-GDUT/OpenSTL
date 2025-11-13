#!/bin/bash

export PYTHONPATH="$(pwd)"
ROOT=/home/sukui/03.projects/01.pgt/OpenSTL
cd $ROOT

python video_splitter_extractor.py 
    --input_dir ~/01.data/videos \
    --output_dir 
    --seq_len 100