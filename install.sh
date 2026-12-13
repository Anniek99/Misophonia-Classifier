#!/usr/bin/env bash
# TheraPhono installer for the Raspberry Pi. Run it once, in a terminal on the Pi:
#     bash install.sh
# It copies TheraPhono to ~/TheraPhono, installs what it needs, then tests itself.
# Needs internet the first time. Takes about 5 to 10 minutes.
set -e

SRC="$(cd "$(dirname "$0")" && pwd)"
DEST="$HOME/TheraPhono"

# If this is running from a USB stick or the Downloads folder, copy everything to ~/TheraPhono.
if [ "$SRC" != "$DEST" ]; then
    echo "Copying TheraPhono to $DEST ..."
    mkdir -p "$DEST"
    cp -r "$SRC"/. "$DEST"/
fi
cd "$DEST"

if [ "$(uname -m)" != "aarch64" ]; then
    echo
    echo "Note: this doesn't look like 64-bit Raspberry Pi OS (found $(uname -m))."
    echo "If the install fails, re-flash the SD card with 'Raspberry Pi OS (64-bit)'."
    echo
fi

if command -v apt-get >/dev/null 2>&1 && [ -z "$SKIP_APT" ]; then
    echo "Installing the video player, sound tools and Python tools (asks for your password)..."
    sudo apt-get update
    sudo apt-get install -y mpv ffmpeg libportaudio2 python3-venv python3-pip
fi

echo "Setting up Python for TheraPhono..."
# --system-site-packages lets it use the Pi's built-in button library (gpiozero).
python3 -m venv --system-site-packages .venv
.venv/bin/python -m pip install --upgrade pip
if ! .venv/bin/python -m pip install -r requirements_pi.txt; then
    echo "Trying the older sound-model runtime instead..."
    .venv/bin/python -m pip install numpy sounddevice tflite-runtime
fi

echo
echo "Installed. Now testing it..."
echo
.venv/bin/python check.py
echo
echo "TheraPhono is in $DEST"
echo "To start it:   cd ~/TheraPhono   then   bash start.sh"
