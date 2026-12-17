#!/usr/bin/env bash
# One command on the Jetson: open the camera and put a name over every enrolled face.
#
#   bash industry/camera.sh            # USB webcam 0, full screen on the Jetson's monitor (q to quit)
#   bash industry/camera.sh 1          # another camera
#   STAFF="Tauseef,Arsalan" bash industry/camera.sh    # also name these staff (blue tags)
#
# Green = enrolled student, blue = staff, grey = not enrolled (never named, never saved), yellow = still checking.
# Needs the class gallery (module_sg3/gallery_class_v3) copied from the laptop: industry/deploy_jetson.sh does it.
set -e
cd "$(dirname "$0")/.."
source ~/venvs/rollcall/bin/activate
export DISPLAY="${DISPLAY:-:0}"            # show on the Jetson's monitor even when started over SSH
GALLERY="${GALLERY:-module_sg3/gallery_class_v3}"
[ -f "$GALLERY/sface_gallery.npz" ] || { echo "no gallery at $GALLERY: run industry/deploy_jetson.sh on the laptop"; exit 1; }
exec python industry/sg6_run.py --source "${1:-0}" --show --fullscreen --imgsz 640 \
     --gallery "$GALLERY" --staff-names "${STAFF:-Tauseef}" \
     --title "Live camera" --out "runs/camera/$(date +%Y%m%d_%H%M%S)"
