#!/bin/bash
# One-time setup of ~/theraphono inside WSL Ubuntu (the laptop stand-in for the Pi).
# Copies the model, YAMNet and test clips out of the Windows repo, makes small
# 1080p copies of the PAVS videos named by class, and builds a Python 3.13 venv
# with the same TensorFlow the model was trained with (2.21.0).
# Run:  bash setup_wsl.sh
set -e
REPO="/mnt/c/Users/merma/OneDrive/Desktop/Misophonia-Classifier"
PAVS="/mnt/c/Users/merma/Downloads/PAVS videos"
T="$HOME/theraphono"
mkdir -p "$T/finetuned_model" "$T/videos" "$T/ovs_test_segmented"

echo "== model files"
cp "$REPO/finetuned_model/head.keras" "$REPO/finetuned_model/classes.txt" "$T/finetuned_model/"
if [ ! -f "$T/yamnet_full_model/saved_model.pb" ]; then
  src=$(dirname "$(find "$REPO/tfhub_cache" -name saved_model.pb | head -1)")
  cp -r "$src" "$T/yamnet_full_model"
fi
cp -r "$REPO/ovs_test_segmented/." "$T/ovs_test_segmented/"

echo "== videos (class = probable video number from Annie's table)"
make_video() {  # class, source file
  [ -f "$T/videos/$1.mp4" ] && return
  ffmpeg -y -loglevel error -i "$PAVS/$2" -an -vf "scale=-2:1080" -r 30 \
         -c:v libx264 -preset fast -crf 20 -pix_fmt yuv420p "$T/videos/$1.mp4"
  echo "   $1.mp4  <-  $2"
}
make_video wet_chewing   Vid17_P.mp4
make_video gulping       Vid18_P.mov
make_video fork_scraping Vid09_P.mov
make_video pen_clicking  Vid20_P.mp4
make_video sniffling     Vid08_P.mp4

echo "== python 3.13 venv"
if [ ! -x "$T/.venv/bin/python" ]; then
  [ -x "$HOME/tp-venv/bin/uv" ] || "$HOME/tp-venv/bin/pip" install -q uv
  "$HOME/tp-venv/bin/uv" venv --python 3.13 "$T/.venv"
fi
"$HOME/tp-venv/bin/uv" pip install -q --python "$T/.venv/bin/python" \
    tensorflow==2.21.0 numpy scipy sounddevice h5py

echo "== done"
"$T/.venv/bin/python" --version
"$T/.venv/bin/python" -c "import numpy, scipy, h5py, sounddevice; print('numpy', numpy.__version__, '| h5py', h5py.__version__)"
ls -la "$T/videos" "$T/finetuned_model"
du -sh "$T/yamnet_full_model"
