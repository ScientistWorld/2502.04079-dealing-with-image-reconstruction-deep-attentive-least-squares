#!/bin/bash
# Install Python packages into the container overlay.
#
# This script is run by the system on the login node (which has internet)
# inside the container with a persistent overlay. Changes persist across
# job submissions without rebuilding the container.
#
# Put ALL pip installs here, NOT in container.def.
# Only use container.def for the base Docker image and apt-get packages.
#
# IMPORTANT: Install into the SYSTEM Python, not a virtual environment.
# The overlay may be recreated on container rebuilds — a venv inside
# it will be lost and all subsequent jobs will fail.
# Use: uv pip install --system <packages>
# Do NOT create a venv (python -m venv, virtualenv, etc.).

set -e

uv pip install --system \
  torch==2.5.1 \
  numpy==1.23.5 \
  matplotlib==3.7.1 \
  tqdm==4.67.1 \
  tensorboard==2.12.2 \
  h5py==3.8.0 \
  pillow==10.4.0 \
  scikit-image==0.20.0 \
  datasets==3.2.0 \
  standard-imghdr==3.13.0
