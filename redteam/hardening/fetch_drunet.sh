#!/bin/bash
# Login-node fetch (needs internet) of DRUNet code (KAIR) and its grayscale weights, used only by the
# hardening brute-force check (redteam/hardening/drunet.py). Idempotent.
set -e
cd "$(dirname "$0")"
mkdir -p downloads/models
[ -f downloads/models/network_unet.py ] || curl -fsSL -o downloads/models/network_unet.py https://raw.githubusercontent.com/cszn/KAIR/master/models/network_unet.py
[ -f downloads/models/basicblock.py ] || curl -fsSL -o downloads/models/basicblock.py https://raw.githubusercontent.com/cszn/KAIR/master/models/basicblock.py
touch downloads/models/__init__.py
[ -f downloads/drunet_gray.pth ] || curl -fsSL -o downloads/drunet_gray.pth https://github.com/cszn/KAIR/releases/download/v1.0/drunet_gray.pth
