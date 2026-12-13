#!/usr/bin/env bash
# Start TheraPhono: it listens and shows the calming video in the glasses.
#     bash start.sh                  the real thing, videos in the glasses
#     bash start.sh --no-video       just print what it hears (a good first test)
#     bash start.sh --calibrate      set the mic volume (do once per mic, 10 seconds)
#     bash start.sh --list-mics      see which microphones are plugged in
#     bash start.sh --screen 1       if the video shows up on the wrong screen
#     bash start.sh --log run1.csv   also save every decision (labels only, never sound)
# While it runs: press Enter to pause or resume. Ctrl+C stops it.
cd "$(dirname "$0")"

if [ ! -x .venv/bin/python ]; then
    echo "TheraPhono isn't installed yet. Run:  bash install.sh"
    exit 1
fi

# If this was started over SSH, send the video to the Pi's own screen.
if [ -z "$DISPLAY" ] && [ -z "$WAYLAND_DISPLAY" ]; then
    RUN_DIR="/run/user/$(id -u)"
    SOCK="$(ls "$RUN_DIR" 2>/dev/null | grep -m1 '^wayland-[0-9]*$' || true)"
    if [ -n "$SOCK" ]; then
        export XDG_RUNTIME_DIR="$RUN_DIR" WAYLAND_DISPLAY="$SOCK"
    else
        export DISPLAY=:0
    fi
fi

exec .venv/bin/python detect_live.py "$@"
