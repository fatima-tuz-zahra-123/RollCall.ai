#!/usr/bin/env bash
# One command on the Jetson: open the camera and put a name over every enrolled face.
#
#   bash industry/camera.sh            # the Jetson's camera (CSI ribbon camera if fitted, else USB webcam 0),
#                                      # full screen on the Jetson's monitor (q to quit)
#   bash industry/camera.sh 1          # USB webcam 1;  csi / csi1 = ribbon camera 0 / 1
#   STAFF="Tauseef,Arsalan" bash industry/camera.sh    # also name these staff (blue tags)
#
# Green = enrolled student, blue = staff, grey = not enrolled (never named, never saved), yellow = still checking.
# Needs the class gallery (module_sg3/gallery_class_v3) copied from the laptop: industry/deploy_jetson.sh does it.
set -e
cd "$(dirname "$0")/.."                    # works from any folder: bash ~/RollCall.ai/industry/camera.sh
source ~/venvs/rollcall/bin/activate
if pkill -INT -f "[i]ndustry/sg6_run.py"; then   # the CSI camera takes one program at a time: close an older run
  echo "closing the previous RollCall camera run..."; sleep 3
fi
if [ -z "$DISPLAY" ]; then                 # started over SSH: use the desktop on the Jetson's monitor
  export DISPLAY=":$(ls /tmp/.X11-unix 2>/dev/null | sed 's/^X//' | sort -n | tail -1)"
  for XA in /run/user/$(id -u)/.mutter-Xwaylandauth.* /run/user/$(id -u)/gdm/Xauthority; do
    if [ -f "$XA" ]; then export XAUTHORITY="$XA"; break; fi
  done
fi
GALLERY="${GALLERY:-module_sg3/gallery_class_v3}"
SRC="${1:-auto}"
if [ "$SRC" = auto ]; then                 # a Bayer sensor on /dev/video0 = CSI ribbon camera (needs NVIDIA's pipeline)
  if v4l2-ctl -d /dev/video0 --list-formats 2>/dev/null | grep -qE "RG10|RG12|BG10|GB10"; then SRC=csi; else SRC=0; fi
fi
[ -f "$GALLERY/sface_gallery.npz" ] || { echo "no gallery at $GALLERY: run industry/deploy_jetson.sh on the laptop"; exit 1; }
exec python industry/sg6_run.py --source "$SRC" --show --fullscreen --imgsz 640 \
     --gallery "$GALLERY" --staff-names "${STAFF:-Tauseef}" \
     --title "Live camera" --preview runs/camera/latest.jpg --out "runs/camera/$(date +%Y%m%d_%H%M%S)"
