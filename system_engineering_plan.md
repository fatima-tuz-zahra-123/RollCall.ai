# System Engineering Plan: RollCall.ai (OEL, CS-477)

> Every number here was measured and says where. Items marked ⏳ are still to be measured on the Jetson
> or confirmed by the team before submission; they are listed in [Open items](#open-items) at the end.

## Team details

| | |
|---|---|
| Project | **Attendance** (Project 1: Automatic Class Attendance Monitoring) |
| Group number | G2-A2 |
| Group leader | Rameen Khan |
| SG-6 members | Rameen Khan (the only SG-6 member) |
| Date of submission | 10 December 2026 |

## 2. Common platform

| Item | Team's answer |
|---|---|
| Jetson board and OS | **Jetson Orin Nano 8 GB Developer Kit (Super)**. **JetPack 7.2: Jetson Linux R39.2.1, Ubuntu 24.04, kernel 6.8** (`/etc/nv_tegra_release`). The board came with JetPack 7.2 rather than the JetPack 6 that SG-6's flash script installs, so we kept it and made `embedded_sg6/setup_jetson.sh` handle both; it ends with an `[OK]` checklist (PyTorch on GPU included). |
| Power supply | The stock 19 V DC adapter that came in the dev-kit box, into the barrel jack. Not powered from USB-C. Measured board input power during the full pipeline: **9.9 W mean** in 25 W mode, **13.3 W** in MAXN SUPER (`tegrastats` VDD_IN). |
| Storage | **128 GB NVMe SSD** (LITE-ON CA1-8D128) in the M.2 slot, holding the OS and everything else (16 of 116 GB used). Backup: the code is on GitHub; models are re-downloadable; the private gallery is also kept on a group member's laptop (not GitHub). No disk image: a rebuild is `setup_jetson.sh` plus copying the gallery. |
| Cooling | Dev-kit heatsink with its PWM fan (fan at PWM 107/255 during the run). Peak temperature over the full 70-minute lecture: **67.5 °C** in MAXN SUPER with both GPU models, 59.7 °C in 25 W (`tegrastats`); no throttling seen. |
| Display | The Orin Nano dev kit has a **DisplayPort** output only, so the evaluator's monitor uses a DP cable or a DP-to-HDMI adapter. `integration/rollcall.py --show` displays the annotated stream: boxes, track IDs, names, and "present X/Y". |
| Network | **Ethernet** (1 Gb/s) to the campus LAN: reaches the camera stream and the internet for installing packages, and we SSH into it from a laptop on the same network with a key. USB-C to a laptop (`192.168.55.1`) also works for SSH. |
| Software stack | Python 3.12, **PyTorch 2.14.1 + torchvision 0.29.1, CUDA 13.0 build** (from download.pytorch.org; it brings its own CUDA and cuDNN libraries, so no JetPack CUDA toolkit install), Ultralytics 8.4.173 (YOLOv12n), OpenCV 5.1 (YuNet + SFace), NumPy, SciPy (Hungarian), in `~/venvs/rollcall`. PyTorch warns that this build does not list the Orin GPU (compute 8.7), so we checked it: YOLOv12n-face on the GPU gave the same 29 faces as on the CPU, boxes 0.00 px apart. TensorRT is not installed on JetPack 7 here; SG-1 runs on the GPU through PyTorch, and SG-3's SFace model runs on the GPU too, converted from the same ONNX file with onnx2torch (`integration/sface_gpu.py`; embeddings match OpenCV's at cosine ≥ 0.99997 on real classroom faces). |
| Start-up method | Command (section 5), or auto-start: `embedded_sg6/rollcall.service` (systemd) starts RollCall on boot and restarts it 5 s after any stop. |
| Power mode | **MAXN SUPER** + `sudo jetson_clocks` for the demo (CPU 1.728 GHz). Switching to it needs a reboot: `echo YES \| sudo nvpmodel -m 2`. Effect on the same 3-minute segment: 25 W 357 ms/frame, 25 W + `jetson_clocks` 333 ms, **MAXN SUPER 279 ms (3.49 FPS)**, at 9.9 → 13.3 W. The 70-minute run was in 25 W. |
| Enclosure and cabling | No case: the dev kit sits on its own stand on the lab desk, fan on top, with free air around it. Cables: 19 V power, DisplayPort (to the monitor through a DP adapter), 2 x USB (keyboard, mouse), Ethernet. Photos: `embedded_sg6/photos/`. |

## 3. Project 1: Automatic Class Attendance Monitoring

### 3.1 Live-stream input

| Item | Team's answer |
|---|---|
| Network connection | Jetson on Ethernet in the campus LAN (the same network the classroom camera/NVR would be on). We were not given access to the live classroom stream, so every result here comes from the classroom recordings, read through the same `rollcall.py` path. |
| Reading the stream | OpenCV `VideoCapture` (FFmpeg backend) on the stream URL, in a background thread (`LiveFrames` in `integration/rollcall.py`). |
| Stream configuration | The URL (with its login) is in the `ROLLCALL_STREAM` environment variable, loaded from `~/.rollcall.env` on the Jetson (`chmod 600`). It is never in the code or in git. |
| Latency | The reader thread keeps only the **newest** frame. If the pipeline is slower than the camera, old frames are skipped, so the output never falls behind the live feed. SG-5 gets observations at a fixed 2 per second (the rate its thresholds were tuned at), whatever the FPS. |
| Interruptions | If a read fails: release, reconnect every 2 s, count the drop (`stream_drops` in `summary.json`). Tracker and attendance state stay in memory during a drop; attendance is written to disk every 30 s. After 30 s with no frame the program writes the final attendance and exits, and the service restarts it into a new folder (earlier files are kept). Not tested on a live stream: we had no access to one (all results are from the recordings). |
| Resolution and FPS | The classroom recordings are 2560x1440 at 25 fps. SG-1 runs at `imgsz 1280`: in our SG-1 review, 1280 and 2560 found the same faces and 2560 was 10x slower. Achieved FPS: section 7. |

### 3.2 Own camera

Not used. The live classroom stream has priority, and its ceiling cameras see the whole room. A laptop webcam (`--source 0`) is used only for bench tests.

### 3.3 Items required: attendance

| Item | Purpose | Quantity |
|---|---|---|
| Jetson Orin Nano 8 GB Developer Kit (with SSD) | Runs the whole pipeline | 1 |
| 19 V DC power adapter (dev kit) | Powers the Jetson | 1 |
| Ethernet cable (Cat 6) | Jetson to the classroom LAN / camera stream | 1 |
| DisplayPort cable or DP-to-HDMI adapter + monitor | Shows the annotated output to the evaluator | 1 |
| USB keyboard + mouse; USB-C data cable to a laptop | Local login / SSH for setup and recovery | 1 each |

## 4. Project 2: Driver Drowsiness Monitoring

Not applicable: G2-A2 is the attendance project.

## 5. Power-on and recovery procedure

| Step | Action | Expected result |
|---|---|---|
| 1 | Connect Ethernet, monitor (DP) and keyboard, then the 19 V power. | Green power LED; Ubuntu desktop in about 1 minute. |
| 2 | Open a terminal (or SSH from a laptop: over the LAN, or `ssh rameen@192.168.55.1` on USB-C). `cd ~/RollCall.ai && source ~/venvs/rollcall/bin/activate` | Prompt shows `(rollcall)`. |
| 3 | `nvpmodel -q` then `sudo jetson_clocks` | Prints `NV Power Mode: MAXN_SUPER`; clocks locked to maximum. |
| 4 | `set -a; source ~/.rollcall.env; set +a` then `python -c "import cv2,os; print(cv2.VideoCapture(os.environ['ROLLCALL_STREAM']).read()[0])"` | Prints `True` (the stream is reachable). |
| 5 | `python integration/rollcall.py --show --out runs/eval` (or `sudo systemctl start rollcall`) | Window with the live classroom, a box and track ID on each face, and names once identities lock. The terminal prints FPS and "present X/Y" every 30 s. |
| 6 | At the end of the session press `q` (or `Ctrl+C`). | `runs/eval/attendance.csv` (Present / Absent / Uncertain per enrolled student), `summary.json` (FPS, latency, memory). |

| Item | Team's answer |
|---|---|
| Recovery | Stream drop: automatic reconnect every 2 s (above). Program crash or reboot: `rollcall.service` restarts it within 5 s into a new `runs/live/<time>/` folder, and the attendance written every 30 s before the crash stays on disk. |
| Continuous run | Jetson, final version (MAXN SUPER, SG-1 and SG-3 on the GPU): the **full 70-minute lecture at 5 fps input** (CR #29, 21,016 frames) with `bench_rollcall.sh`, processed in 41 min: no crash, no stream drop, 8.58 FPS, temperature 64.6 °C at the end (67.5 °C peak), memory flat (3.94 GB mean, 4.07 GB peak). Earlier version (25 W, SG-3 on the CPU, 2.5 fps input): the same lecture, 10,508 frames, also no failure. |

## 6. System architecture and connection diagrams

### Hardware connection diagram

```mermaid
flowchart LR
    CAM["Classroom IP camera / NVR\n(2560x1440, 25 fps)"] -- RTSP over Ethernet --> SW["Classroom LAN switch"]
    SW -- "Cat 6 Ethernet (RJ45)" --> J["Jetson Orin Nano 8 GB\n+ NVMe SSD (M.2)"]
    PSU["19 V DC adapter"] -- "DC barrel jack" --> J
    J -- "DisplayPort (DP-to-HDMI adapter if needed)" --> MON["Monitor for the evaluator"]
    KB["USB keyboard + mouse"] -- USB-A --> J
    LAP["Laptop (setup / SSH)"] -- "USB-C data, 192.168.55.1" --> J
```

No speaker or buzzer: attendance needs no alert.

### Software data-flow diagram

```mermaid
flowchart TD
    S["Camera stream\nLiveFrames thread keeps the newest frame"] -->|"BGR frame 2560x1440 + timestamp"| SG1
    SG1["SG-1 Detection\nYOLOv12n-face on the GPU (PyTorch CUDA), imgsz 1280"] -->|"faces: box [x,y,w,h] + det_conf"| SG4a
    SG4a["SG-4 Tracking\nKalman + two-stage Hungarian (IoU)"] -->|"track_id per face + which tracks are due for recognition"| SG2
    SG2["SG-2 Quality + alignment\nYuNet 5 points in box, align to 112x112,\nsize / confidence / pose / light / blur gates"] -->|"aligned face 112x112x3 BGR or reject reason"| SG3
    SG3["SG-3 Recognition\nSFace 128-d embedding on the GPU (one FP16 batch per frame) vs enrolled gallery"] -->|"best_match + cosine score"| SG4b
    SG4b["SG-4 Identity evidence\nlock a student ID after 3 agreeing results"] -->|"{timestamp, track_id, student_id, confidence, quality} at 2 Hz"| SG5
    SG5["SG-5 Attendance decision\nN-of-M: 20 confident sightings in 60 s"] -->|"per student: Present / Absent / Uncertain, first/last seen"| SG6
    SG6["SG-6 Output on the Jetson\nmonitor view, attendance.csv / .json, tracks.jsonl, summary.json"]
```

| Item | Team's answer |
|---|---|
| Module execution | **One Python program** (`integration/rollcall.py`): a main loop calls the six modules in order on each frame, plus **one reader thread** for the stream. Why: the 8 GB is shared by CPU and GPU, and separate processes would each load their own models and copy 2560x1440 frames between them. Sequential stages also make per-module latency measurable. SG-1 and SG-3 run on the GPU (SG-3 embeds all faces of a frame in one batch); SG-2's small YuNet landmark model runs on the CPU. |
| Data exchange | **Function calls** with in-memory NumPy arrays and dicts in the frozen V1 formats (`interfaces/sg2_v1_interface.md`, `interfaces/sg3_v1_interface.md`, `interfaces/sg5_interface_v1.md`). Files only for outputs and logs. |

## 7. Performance targets and resource budget

Targets were set before testing. "Laptop (CPU)" is the measured baseline on our development laptop (PyTorch CPU build, no GPU); the Jetson column is the one that counts.

| Requirement | Target | Measured on Jetson | Met? |
|---|---|---|---|
| End-to-end FPS | ≥ 2 FPS (SG-5 needs 2 observations/s) | **7.25 FPS** MAXN SUPER with SG-3 on the GPU (3.49 with SG-3 on the CPU; 2.59 in 25 W; laptop CPU 2.96) | Yes |
| End-to-end latency (frame to output) | ≤ 1 s | **133 ms mean, 144 ms p95** MAXN SUPER with SG-3 on the GPU (279 / 334 ms with SG-3 on the CPU; 357 / 430 ms in 25 W) | Yes |
| Decision time (attendance marked) | ≤ 60 s after a student is first visible | **11.4 s** for each of the 5 students marked Present: the earliest SG-5's rule allows (20 confident sightings; this run fed SG-5 at 1.67 per second, now fixed to 2, which gives about 10 s) | Yes |
| System-level accuracy: attendance precision / recall vs manual roll call (enrolled students) | precision ≥ 0.9, recall ≥ 0.8 | Full 70-min lecture, 14 enrolled: **precision 12/12 = 1.00, recall 12/13 = 0.92** (one present student missed; the one absent student was left Uncertain, not Present). Strict reading: one Present decision (a student who was in class for about 40 min) came from other people's faces, so 11/12 = 0.92. Ground truth: a group member's manual check of every decision against the video (verification sheet: enrollment photo next to the faces the system matched). Final version (5 fps input, SG-3 on the GPU), same check: **precision 11/11 = 1.00, recall 11/13 = 0.85** (the absent student now correctly Absent; one more present student left Uncertain, the one whose earlier Present rested mostly on other people's faces). | Yes |
| Continuous run time without failure | ≥ 70 min (one full lecture) | **70 min** at 5 fps input (21,016 frames, 0 failures, 0 stream drops; final version) | Yes |

Jetson run (`embedded_sg6/bench_rollcall.sh`, 25 W mode): CR #29 recording, 35:00–38:00, every 5th frame (5 FPS input), 900 frames, 25,012 SG-1 detections, 125 confirmed tracks, 2 identity conflicts resolved, 14 enrolled students. It marked the **same 5 students Present** as the laptop run on the same segment. Outputs in `runs/jetson_cr29_3min_pt/` (kept local: they contain names). The same segment in MAXN SUPER (`runs/jetson_cr29_3min_maxn/`) gave the same 5 Present.

Full lecture (25 W, every 10th frame = 2.5 FPS input, which the Jetson keeps up with in real time, as in live mode): 70 min, 10,508 frames, 3.04 FPS, 274 ms mean / 396 ms p95, 2,722 confirmed tracks, 67 identity conflicts resolved. Attendance: 12 Present, 1 Uncertain, 1 Absent of 14 enrolled; 1 class-list student not enrolled. Those decisions were checked by hand: see the accuracy row above. At the level of single matches it is weaker: about 56 of 72 matched faces on the verification sheet were the right person; most mistakes were people outside the enrolled set getting an enrolled name. SG-5's 20-sightings rule filters most of them out, which is why the attendance is still right.

Milliseconds per frame, by module (mean):

| Module | Jetson MAXN SUPER, SG-3 on GPU | Jetson MAXN SUPER | Jetson 25 W | Laptop CPU | Runs on (final) |
|---|---|---|---|---|---|
| SG-1 detection | 57 | 57 | 70 | 175 | Jetson GPU |
| SG-2 quality + alignment | 53 | 53 | 69 | 44 | CPU |
| SG-3 recognition | **20.5** | 166 | 214 | 91 | Jetson GPU |
| SG-4 tracking | 3.2 | 3.1 | 4.0 | 2.5 | CPU |
| SG-5 decision | 0.1 | 0.1 | 0.1 | 0.1 | CPU |
| **Total** | **133** | **279** | **357** | **313** | |

| Resource (full pipeline running, Jetson) | Measured value | How measured |
|---|---|---|
| Memory used (of 8 GB) | **3.86 GB peak** for the whole board (7.5 GB usable), of which the RollCall process is **2.18 GB** peak RSS (PyTorch, CUDA libraries, both GPU models); swap unused | `tegrastats` RAM; `peak_rss_mb` in `summary.json` |
| GPU utilisation | **44% mean**, 99% peak with SG-1 and SG-3 on the GPU (13% when only SG-1 used it) | `tegrastats` GR3D_FREQ |
| CPU utilisation | **52% mean** over 6 cores (59% peak); was 78.5% with SG-3 on the CPU | `tegrastats` CPU, averaged over cores |
| Power | **14.2 W mean** board input in MAXN SUPER with SG-3 on the GPU (9.9 W in 25 W) | `tegrastats` VDD_IN |
| Temperature | **64.6 °C at the end of the 70-min run** in MAXN SUPER with both GPU models (67.5 °C peak); 58.0 °C end in 25 W | `tegrastats` tj |
| Heaviest module and how it was optimised | Was **SG-3** (166 of 279 ms in MAXN SUPER: SFace on the CPU, one face at a time, while the GPU sat idle 83% of the time). Fix: the same SFace model on the GPU, all faces of a frame in one FP16 batch (`integration/sface_gpu.py`): **166 → 20.5 ms**, end to end **279 → 133 ms (3.49 → 7.25 FPS)**, same attendance. Before that, SG-1 moved to the GPU: 1666 → 70 ms per frame. Also: `imgsz 1280` instead of 2560 (same faces, 10x faster); importing Ultralytics set OpenCV to 1 thread (SG-3 6 → 32 ms per face), fixed by restoring the threads; cuDNN autotuning left off because the batch size changes every frame (it caused 50 ms spikes and +1.6 GB RAM). Now SG-1 (57 ms, GPU) and SG-2 (53 ms, CPU) are the largest. | per-module timers in `summary.json` |

## 8. Data privacy (attendance project)

| Item | Team's answer |
|---|---|
| Consent | The enrollment photos are of the classmates working on the attendance project, who gave them for this course project (capture session 15 Oct 2026); students on other projects were not photographed. The classroom recordings were provided for the course. The lab engineer told us to use only the photos we have. Every other face is reported as "not enrolled" and never named. |
| Storage | Enrollment photos, the SFace gallery (128-d embeddings) and attendance files are stored only on the Jetson's SSD and one group member's laptop. Students are stored under pseudonymous IDs (`S` + hash); the ID-to-name lookup is a separate private file (`module_sg3/gallery_class/student_lookup.private.json`). |
| Access | Group members with the Jetson login, and the course staff during the evaluation. |
| GitHub | `.gitignore` blocks `private_data/`, `private_runs/`, `runs/`, `module_sg3/gallery_class*/`, `*.mp4`, `*.npz`, `*.heic`. The repo holds code and aggregate numbers only; no face images, videos, embeddings or names. |
| Deletion | After the final evaluation of the project, the gallery, enrollment photos, recordings and run outputs are deleted from the Jetson and the laptop. |

## 9. Evidence and sources

| Item | Team's answer |
|---|---|
| Photos of the complete setup | `embedded_sg6/photos/setup_desk.jpg` (Jetson, monitor, keyboard/mouse, Ethernet; terminal text blurred) and `embedded_sg6/photos/jetson_board.jpg` (board and cabling close-up). |
| Test results (FPS, latency, run time) | Section 7; `runs/*/summary.json` and `tegrastats_summary.json` from `embedded_sg6/bench_rollcall.sh`. |
| Sources consulted | Ultralytics NVIDIA Jetson guide (https://docs.ultralytics.com/guides/nvidia-jetson/); NVIDIA Jetson Orin Nano Developer Kit user guide; OpenCV Zoo YuNet and SFace models (https://github.com/opencv/opencv_zoo); NVIDIA Jetson Linux developer guide (tegrastats, nvpmodel); SG-5's algorithm comparison (`evaluation/compare.py`). |
| Known issues and planned fixes | 1. Open-set confusion: classmates outside the gallery can borrow an enrolled name (about 1 in 4 single matches was wrong on the hand check; SG-5's 20-sighting rule absorbs most of them, but one Present decision rested on other people's faces). Tried: enrolling the people who get confused (22-person gallery, same lecture, nothing else changed): they were then recognised as themselves, but attendance did not improve (precision 1.00 to 0.92: one absent student marked Present; the same student still missed), so the 14-student gallery stays the default. Next: set SG-3's threshold on a separate stranger set, never on the test lecture. 2. One present student was missed: too few accepted faces; more enrollment views. 3. Done: SG-3 moved to the GPU (3.49 → 7.25 FPS); the next candidate is SG-2's landmark model (53 ms on the CPU). 4. The PyTorch CUDA 13 build does not officially list the Orin GPU; we checked its output against the CPU (identical boxes), and the JetPack 6 route in setup_jetson.sh stays as the fallback. 5. Not yet tested on the live classroom stream (no access); the reconnect logic is in place. |

## Open items

- [x] Jetson facts: JetPack 7.2 / R39.2.1, 128 GB NVMe SSD, dev-kit fan.
- [x] Power: stock dev-kit adapter; MAXN SUPER vs 25 W measured.
- [x] Case / mounting: none, dev kit on the desk (photos).
- [x] Jetson run: `bench_rollcall.sh` on the 3-minute segment (2.59 FPS, same attendance as the laptop).
- [x] Jetson run: full 70-minute lecture, no failure.
- [x] Manual check of the full-lecture decisions: precision 1.00 (strict 0.92), recall 0.92.
- [x] Stream drop test: not possible, no live stream access (recordings only).
- [x] SG-6 members, consent, deletion date, setup photos.
