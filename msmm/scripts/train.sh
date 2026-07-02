#!/bin/bash

DIR=..

GPU_IDX=${2:-0}

cd /root/autodl-tmp/ghh/ToCMGL-main/msmm/scripts && CUDA_VISIBLE_DEVICES=$GPU_IDX python3 \
  $DIR/train.py --config=$1
