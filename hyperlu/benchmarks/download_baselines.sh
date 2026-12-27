#!/usr/bin/env bash
# Fetch third-party comparison solvers (binary-only distributions; NOT redistributed in this repo).
#   HYLU      : https://github.com/chenxm1986/hylu        (X. Chen, arXiv:2509.07690)
#   SubtreeLU : https://github.com/THU-numbda/SubtreeLU   (J. Cheng, Y. Zhang, W. Yu, ICCAD 2025)
# Please read and respect each project's license (evaluation / research use).
set -euo pipefail
DIR="${1:-third_party}"
mkdir -p "$DIR"
[ -d "$DIR/hylu" ]      || git clone --depth 1 https://github.com/chenxm1986/hylu.git "$DIR/hylu"
[ -d "$DIR/SubtreeLU" ] || git clone --depth 1 https://github.com/THU-numbda/SubtreeLU.git "$DIR/SubtreeLU"
echo "HYLU      : export HYLU_LIB=$PWD/$DIR/hylu/centos7_x64_mkl/libhylu.so HYLU_C_LIB=$PWD/$DIR/hylu/centos7_x64_mkl/libhylu_c.so"
echo "SubtreeLU : make bench_subtreelu SUBTREELU_DIR=$DIR/SubtreeLU"
