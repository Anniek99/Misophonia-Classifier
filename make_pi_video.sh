#!/usr/bin/env bash
# Turn one real calming video into a quick-starting Pi version, saved in pavs_videos/.
#     bash make_pi_video.sh  path/to/original_video.mp4  pen_clicking
# The second word must be one of:
#     wet_chewing  gulping  fork_scraping  pen_clicking  sniffling
# It makes the video 720p, removes its sound, and adds a keyframe every second so it starts fast.
set -e

if [ $# -ne 2 ]; then
    echo "Usage: bash make_pi_video.sh  ORIGINAL_VIDEO  SOUND_NAME"
    echo "SOUND_NAME is one of: wet_chewing gulping fork_scraping pen_clicking sniffling"
    exit 1
fi
case "$2" in
    wet_chewing|gulping|fork_scraping|pen_clicking|sniffling) ;;
    *) echo "'$2' isn't one of: wet_chewing gulping fork_scraping pen_clicking sniffling"; exit 1 ;;
esac
if [ ! -f "$1" ]; then
    echo "Can't find the video: $1"
    exit 1
fi

IN="$(cd "$(dirname "$1")" && pwd)/$(basename "$1")"
cd "$(dirname "$0")"
mkdir -p pavs_videos
ffmpeg -loglevel error -y -i "$IN" -vf "scale=-2:720" -c:v libx264 -preset veryfast -crf 23 \
    -g 30 -pix_fmt yuv420p -an "pavs_videos/$2.mp4"
echo "Saved pavs_videos/$2.mp4"
