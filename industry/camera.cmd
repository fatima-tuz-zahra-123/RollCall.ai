@echo off
rem Laptop (Windows): open the webcam and put a name over every enrolled face. Press q in the window to quit.
rem   industry\camera.cmd        webcam 0
rem   industry\camera.cmd 1      another camera
rem Green = enrolled student, blue = staff, grey = not enrolled (never named, never saved), yellow = still checking.
cd /d "%~dp0.."
set CAM=%1
if "%CAM%"=="" set CAM=0
python industry\sg6_run.py --source %CAM% --show --imgsz 640 --gallery module_sg3\gallery_class_v3 --staff-names Tauseef --title "Live camera" --out runs\camera\laptop
