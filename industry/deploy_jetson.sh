#!/usr/bin/env bash
# Run on the LAPTOP (Git Bash) from the repo root: puts the industry code and the private files on the Jetson.
#
#   bash industry/deploy_jetson.sh          # ssh alias "jetson" (laptop on plain eduroam, not eduroam_5G)
#
# Code comes from GitHub (branch industry-solution). The gallery, staff photos' embeddings and the ONNX detector
# are private / git-ignored, so they are copied over SSH, never through GitHub.
set -e
J="${1:-jetson}"
echo "== code"
ssh "$J" 'cd ~/RollCall.ai && git fetch -q origin && git checkout -q industry-solution && git pull -q --ff-only && git log --oneline -1'
echo "== private files (gallery, staff, detector)"
ssh "$J" 'mkdir -p ~/RollCall.ai/module_sg1/weights ~/RollCall.ai/module_sg2/models ~/RollCall.ai/module_sg3/models'
scp -rpq module_sg3/gallery_class_v3 module_sg3/gallery_staff "$J":RollCall.ai/module_sg3/
scp -pq module_sg1/weights/yolov12n-face.onnx "$J":RollCall.ai/module_sg1/weights/
scp -pq module_sg2/models/face_detection_yunet_2023mar.onnx "$J":RollCall.ai/module_sg2/models/
scp -pq module_sg3/models/face_recognition_sface_2021dec.onnx "$J":RollCall.ai/module_sg3/models/
echo "== checks on the Jetson GPU"
ssh "$J" 'cd ~/RollCall.ai && source ~/venvs/rollcall/bin/activate && python -c "import torch, onnx2torch; print(\"torch\", torch.__version__, \"cuda\", torch.cuda.is_available())" && python industry/sg4_track.py && ls /dev/video* 2>/dev/null || echo "no camera plugged in yet"'
echo "== done. On the Jetson:  cd ~/RollCall.ai && bash industry/camera.sh"
