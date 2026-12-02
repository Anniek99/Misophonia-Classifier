#!/bin/bash
# Shows a test pattern, then solid blue, on the XREAL glasses for 5 s each.
# Uses the same persistent mpv + socket setup the detector will use.
# Run inside Ubuntu, from this folder:  bash glasses_test.sh
#
# Windows ignores where Linux asks to put a window, so mpv opens on the laptop
# and move_to_glasses.ps1 (run on the Windows side) moves it onto the glasses.
# --auto-window-resize=no stops mpv re-centering the window on every new video.
HERE=$(cd "$(dirname "$0")" && pwd)
SOCK=/tmp/theraphono-mpv.sock
rm -f "$SOCK"
mpv --idle=yes --force-window=yes --no-border --title=theraphono --no-audio --loop-file=inf \
    --no-osc --osd-level=0 --cursor-autohide=always --keepaspect-window=no \
    --auto-window-resize=no --geometry=1920x1080 \
    --input-ipc-server="$SOCK" >/tmp/mpv.log 2>&1 &
for i in $(seq 1 50); do [ -S "$SOCK" ] && break; sleep 0.1; done
send() { echo "$1" | socat - UNIX-CONNECT:"$SOCK" >/dev/null; }

send '{"command":["loadfile","av://lavfi:testsrc2=size=1920x1080:rate=30","replace"]}'
sleep 1
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "$(wslpath -w "$HERE/move_to_glasses.ps1")"
sleep 5
t0=$(date +%s%N)
send '{"command":["loadfile","av://lavfi:color=c=blue:size=1920x1080:rate=30","replace"]}'
t1=$(date +%s%N)
echo "Switched to blue in $(( (t1-t0)/1000000 )) ms (command time, not glass-to-eye time)"
sleep 5
send '{"command":["quit"]}'
