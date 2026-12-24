#!/bin/sh
# Keep the packaged copy of data/ identical to the repo-root data/.
set -e
cd "$(dirname "$0")"
cp data/*.yaml src/box_sizer/data/
