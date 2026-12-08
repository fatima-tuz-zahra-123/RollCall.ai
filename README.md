Real-Time Embedded Classroom Attendance System

RollCall.ai is an end-to-end, edge-deployed computer vision pipeline designed for automated classroom attendance tracking. Engineered specifically for the NVIDIA Jetson Orin Nano 8GB, the system replaces manual roll calls with continuous multi-face detection, quality filtering, open-set identification, multi-person tracking, and temporal decision fusion.
Rather than relying on isolated single-frame classifications, RollCall.ai aggregates visual evidence across video frames to eliminate false positives and ensure high-confidence attendance logging under variable lighting, poses, and occlusions.

System Architecture & Sub-Group Pipeline

The system is structured as a progressive multi-module pipeline, divided across 6 dedicated technical sub-groups (SG1–SG6):



                        [ Live Camera Feed ]
                                 │
                                 ▼
                     ┌───────────────────────┐
                     │  SG-1: Face Detection │  (Frame -> Face Bounding Boxes)
                     └───────────┬───────────┘
                                 │
                                 ▼
                     ┌───────────────────────┐
                     │ SG-2: Alignment & QA  │  (Face ROI -> Normalized Face / Reject)
                     └───────────┬───────────┘
                                 │
                                 ▼
                     ┌───────────────────────┐
                     │  SG-3: Recognition    │  (Normalized Face -> Student ID / Unknown)
                     └───────────┬───────────┘
                                 │
                                 ▼
                     ┌───────────────────────┐
                     │  SG-4: Multi-Tracking │  (Detections -> Persistent Track IDs)
                     └───────────┬───────────┘
                                 │
                                 ▼
                     ┌───────────────────────┐
                     │  SG-5: Decision Logic │  (Tracks/IDs -> Attendance Record)
                     └───────────┬───────────┘
                                 │
                                 ▼
                    [ Final Attendance Report ]

  ═══════════════════════════════════════════════════════════════════════
   SG-6: Embedded Deployment, Optimization & System Integration (Jetson)
  ═══════════════════════════════════════════════════════════════════════

## Run the whole system

One program runs all six modules: `integration/rollcall.py`.

    python integration/rollcall.py --source "lecture.mp4" --start 2100 --duration 180 --save-video
    python integration/rollcall.py --source 0 --show            # webcam
    python integration/rollcall.py                              # live stream from $ROLLCALL_STREAM

It writes `attendance.csv` / `attendance.json` (every 30 s and at the end), `tracks.jsonl` and
`summary.json` (FPS, ms per module, memory) into `runs/rollcall/`. Students are enrolled with SG-3's
tools (`module_sg3`); the gallery and the name lookup stay on the machine and are never committed.

| Folder | What is in it |
|---|---|
| `module_sg1` … `module_sg5` | each sub-group's module, tests and experiments |
| `module_sg4/tracker.py` | SG-4's Kalman + Hungarian tracker with identity lock, as a module |
| `integration/` | `rollcall.py` (whole system), `sg1_adapter.py`, SG-1 → SG-2 → SG-3 checks |
| `embedded_sg6/` | Jetson setup, `bench_rollcall.sh` (tegrastats during a run), `rollcall.service` (auto-start) |
| `system_engineering_plan.md` | the OEL system engineering plan (hardware, data flow, targets, measured results) |

## Privacy

This repo is public. No faces, videos, names or embeddings are committed: only code and numbers.
Class recordings and enrollment photos stay on team machines and on the Jetson.

## AI use

Parts of the code (SG-2, `integration/`, `module_sg4/tracker.py` as a port of SG-4's notebook, and the
SG-6 scripts) were written with the help of an AI coding assistant (Claude Code). Every number in this
repo and in `system_engineering_plan.md` comes from running the code; the people named in each commit
checked and own the work.



