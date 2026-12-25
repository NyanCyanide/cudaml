#!/bin/sh
# Download CIFAR-10 (binary version, 162 MB) into the current folder.
set -e
[ -f cifar-10-batches-bin/test_batch.bin ] && exit 0
curl -fsSLO https://www.cs.toronto.edu/~kriz/cifar-10-binary.tar.gz
echo "c32a1d4ab5d03f1284b67883e8d87530  cifar-10-binary.tar.gz" | md5sum -c -
tar xzf cifar-10-binary.tar.gz
rm cifar-10-binary.tar.gz
