# RollCall.ai: industry solution (proposal)

The course system works (7.25 FPS on a Jetson, full lecture, precision 1.00 / recall 0.85 to 0.92 on a hand check).
It is not a product: one ~$400+ Jetson per classroom, processing 5 frames per second, to decide something that
changes once per lecture. This branch rebuilds it for cost and scale. Same six stages (SG-1 to SG-6), every line
written by us, one method per stage, each one chosen by a measurement we can defend.

## The decision: one server per building, not one box per classroom

| Option | Hardware per classroom | Verdict |
|---|---|---|
| Jetson Orin Nano in every room | ~$400 list (Nov 2026) + SSD, more after import | Works (we measured it), but cost and maintenance grow with every room |
| Raspberry Pi 5 + AI HAT+ (Hailo-8) in every room | ~$110 to $130 HAT + Pi 5 | Cheaper per room, but every model must be recompiled and quantised to INT8 for Hailo; risky on 26 px faces; still a box per room |
| Microcontroller (ESP32-S3 class) | a few dollars | Not possible: it cannot decode a 2560x1440 HEVC stream, and at the 320 px input such chips run, our 26 px faces become 3 px |
| New "smart" face cameras | a new camera per room | Replaces cameras SEECS already has, vendor lock-in, and ceiling-angle faces are the hard case anyway |
| **Central server on the campus LAN, existing cameras** | **nothing** | **Chosen.** One machine reads the classroom streams over the network; cost is shared by every room it serves |

The classrooms already have IP cameras (our recordings come from them). A server in the server room reads their
streams, so a classroom costs nothing new. Video never leaves the campus network.

## Why one machine can serve many rooms (measured, CR #29 recording)

- The stream is HEVC 2560x1440 at **3.2 Mbit/s**: 30 rooms is about 100 Mbit/s, small for a gigabit LAN.
- The camera writes a **keyframe every 2.0 s**. Decoding only keyframes gives a clean frame every 2 s without
  decoding the 48 frames between them.
- Attendance changes once per lecture. Students sit still. A frame every 2 s (0.5 fps) instead of 5 fps is
  **10x less work**. On our Jetson the full pipeline costs 133 ms per frame, so 0.5 fps per room would use about
  7% of it: in theory one Jetson-class machine could serve 10+ rooms. **To be measured, not assumed.**

## Efficiency levers, in order of impact (each gets its own measurement)

1. **Sample at keyframes (0.5 fps), not 5 fps.** Needs a new SG-5 rule for sparse frames (e.g. confidently
   recognised in K of the session's snapshots), tuned on CR #28 and tested on CR #29.
2. **Per-session roster.** From the timetable, match each face only against the students registered for that
   class, not the whole university. Fewer wrong matches, less work.
3. **Batch across rooms.** One GPU batch holds the faces of many rooms (SG-3 already batches per frame).
4. **Run only during scheduled classes.**
5. **One face model stage less.** Use a detector that also outputs the 5 landmarks, so SG-2 needs no second model.

## Product pieces the course system does not have

- **Teacher review**: after class, the teacher sees Present / Absent / Uncertain with face thumbnails and confirms
  the uncertain ones in seconds. Our hand check showed the system is right on most decisions and wrong on a few;
  a 30-second human check closes that gap.
- **Learning from confirmed faces**: faces the teacher confirms become extra templates, so the CCTV-angle gallery
  improves through the semester (this fixes the open-set confusion we measured, with real labels, not tuning).
- **Enrollment with consent**: students upload front and side photos through a web form, with an opt-out
  (manual roll call).
- **Export** to the university's attendance system (CSV first).

## Licences (must be clean before anyone sells or deploys this)

- Ultralytics YOLO (our current SG-1) is AGPL-3.0; Ultralytics' licensing page says private or commercial
  deployment needs an Enterprise licence or open-sourcing the whole project. This branch will not depend on it.
- OpenCV Zoo models we use: YuNet (detector) and SFace (recogniser); check each model's licence file before use.

## Deployment at SEECS (outline)

1. Approval: SEECS administration, IT, and the data-protection / ethics owner (biometric data).
2. Read-only access to the classroom camera streams (NVR) on the camera network.
3. One server in the server room. Nothing installed in classrooms.
4. Pilot in 1 to 2 rooms for 2 to 4 weeks, compared with the manual roll call every session; then scale.

## First experiments (in this order)

| # | Question | Data |
|---|---|---|
| E1 | How low can the sampling rate go before precision / recall drop? | CR #28 (tune) and CR #29 (test); needs the CR #28 roll call |
| E2 | Rooms per machine at the chosen rate (CPU only, then GPU) | throughput benchmark, decode included |
| E3 | Licence-clean detector on our CCTV frames vs the current YOLO | labelled frames from CR #28 / #29 |

## Staff (faculty and lab engineers)

Staff are recognised and named on screen ("Staff: name", blue) but never counted in attendance. Their photos come
from the public SEECS faculty directory, downloaded with Dr Tauseef's approval for this SEECS deployment; they are
kept only on team machines and the Jetson (git-ignored), and anyone can ask to be removed. 142 of 162 people passed
the same enrollment gates as students (20 photos too blurry, dark or small: they need a better photo).

Measured: loading all 142 staff made the system lock a student's face onto a staff member who was not in the room,
and a student lost confident sightings. Loading only the class's own staff (`--staff-names "Tauseef"`) gave the same
student decisions as no staff at all. Rule: **load only the people expected in that room** (the same idea as the
per-session student roster).

## Running it (one classroom, one Jetson)

    python industry/sg6_run.py --staff-names "Tauseef" --show                 # live stream from $ROLLCALL_STREAM
    python industry/sg6_run.py --source lecture.mp4 --start 2100 --duration 180

Each stage file has a self-check (`python industry/sg2_align.py <video>` etc.) comparing it with the course version.
