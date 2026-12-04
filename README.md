# AI Hand Gesture Desktop Controller

Control your screen brightness, switch between windows, and launch applications
using hand gestures tracked by your webcam.

Built on the original **Finger-Gesture Brightness Controller** architecture,
extended with window switching, app launching, and a gesture management system.

---

## Quick start

If you are on Windows and just want it running, from this folder:

```bash
setup.bat
```

That creates a private virtual environment, installs the dependencies,
downloads the ~7.5 MB hand-tracking model, and runs a camera-free self-check.
Then:

```bash
run.bat
```

opens the preview window so you can try it.

> **Self-test** (no webcam needed):
>
> ```bash
> python main.py --self-test
> ```
>
> Runs 23 camera-free checks covering brightness, lock, finger state,
> app launch, and window switch logic.

---

## Table of contents

- [Installation](#installation)
- [Running it](#running-it)
- [Supported gestures](#supported-gestures)
- [Keyboard shortcuts](#keyboard-shortcuts)
- [Configuration](#configuration)
- [Architecture](#architecture)
- [Troubleshooting](#troubleshooting)

---

## Installation

### The easy way

Double-click **`setup.bat`** (or run it from a terminal in this folder). It
creates a `.venv`, installs everything from `requirements.txt`, downloads the
hand-tracking model, and runs the self-check. Skip to
[Running it](#running-it) once it prints *Setup complete*.

### The manual way

**1. Install 64-bit Python.** Any of **3.10 – 3.14** works.

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

**2. Verify without a camera:**

```bash
python main.py --self-test
python main.py --check
```

---

## Running it

```bash
python main.py
```

A preview window opens showing your webcam feed with gesture status overlays.

Other useful invocations:

```bash
python main.py --debug            # verbose logging + tuning panel
python main.py --dry-run --debug  # simulate brightness, never touch display
python main.py --no-ui            # headless performance mode
```

---

## Supported gestures

### 1. Brightness Control (Pinch + Vertical Movement)

| Step | Action |
|------|--------|
| **Pinch** | Touch thumb and index finger together |
| **Hold** | Keep pinching for ~0.15s to arm the control |
| **Move up** | Increase brightness |
| **Move down** | Decrease brightness |
| **Release** | Separate fingers to stop |
| **Spread** | Open thumb and index to maximum → snap to 100% |

Brightness is driven by **movement velocity**, not position. When your fingers
stop moving, brightness stops changing — instantly.

### 2. Window Switching (Index Finger Only Horizontal Swipe)

| Gesture | Action |
|---------|--------|
| **Index finger only** + **Swipe Right** | Switch to next window (`Alt+Tab`) |
| **Index finger only** + **Swipe Left** | Switch to previous window (`Alt+Shift+Tab`) |

Requirements & Behavior:
- **Index Finger Only**: Extend ONLY your index finger (thumb, middle, ring, pinky folded). Confirmed across 3 consecutive frames (`WINDOW_SWITCH_CONFIRM_FRAMES`).
- **Horizontal Movement Only**: Move index finger horizontally (≥0.55 hand-lengths). Vertical finger movement is ignored (`vertical / horizontal ≤ 0.40`).
- **Cooldown**: 1.2-second cooldown after each switch to prevent accidental or repeated window switches.
- **Brightness Protection**: Brightness control and spread-snap are automatically suppressed while pointing your index finger.

### 3. Windowed Mode & Real-Time Window Movement (Closed Fist ✊)

| Gesture | Action |
|---------|--------|
| **Closed Fist** (all 5 fingers folded) | Un-maximize active window to **windowed mode** (never minimizes/closes) |
| **Move Closed Fist** (left / right / up / down) | Move the active window smoothly in real time |

Requirements & Behavior:
- **Multi-frame Confirmation**: Confirmed over 7 consecutive frames (`FIST_CONFIRM_FRAMES`) to eliminate false positives and keep quick fist clenches free for screenshots.
- **Zero Jump Anchoring**: Waits for the window to restore from maximized state and anchors the initial fist position as the reference point (`(0, 0)` delta on start).
- **Smooth Tracking**: Uses rigid palm-center tracking (`wrist` + MCP knuckles), exponential smoothing (`FIST_SMOOTHING_TAU`), per-frame step limiting, and a spatial deadzone (`FIST_MOVE_DEADZONE_PX`) for jitter-free movement.
- **Graceful Continuity**: Tolerates brief 1-2 frame tracking flickers without losing or jumping the window.

### 4. Take Screenshot (Close & Open Fist 2 Times ✊✋✊✋)

| Gesture | Action |
|---------|--------|
| **Close fist → Open hand (×2)** | Take full-screen screenshot and save to Desktop |

Requirements & Behavior:
- **Double Cycle**: Close your fist and open your hand **2 times** within 3.5 seconds (`SCREENSHOT_SEQUENCE_TIMEOUT`).
- **Saves to Desktop**: Automatically saves timestamped PNG files (`screenshot_YYYY-MM-DD_HH-MM-SS.png`) to your Windows Desktop folder asynchronously without freezing the camera feed.
- **Drag Protection**: Dragging a window with a closed fist automatically resets the screenshot counter so window moves never trigger unintended screenshots.
- **Visual Feedback**: Displays `SNAP 1/2` progress after the first cycle and `Screenshot Saved to Desktop!` when captured, with a 3.0-second cooldown.

### 5. YouTube Launch (Middle Finger Gesture)

| Gesture | Action |
|---------|--------|
| **Middle finger up** (others folded) | Opens Chrome → YouTube |

Requirements:
- Middle finger extended, index/ring/pinky folded
- Must hold the gesture for **1 second** (multi-frame confirmation)
- 5-second cooldown after firing
- Will not trigger repeatedly while the gesture is held
- Falls back to the default browser if Chrome is not found

### 6. Screen Lock (Thumb + Index + Pinky Up — 🤟)

| Gesture | Action |
|---------|--------|
| **Thumb, Index & Pinky extended (🤟)** | Lock the workstation instantly (Win+L) |

Requirements & Behavior:
- **Instant Pose Recognition**: Extend thumb, index, and pinky while keeping middle and ring fingers folded into the palm (the 🤟 "I Love You" / Spider-Man web-shooter gesture).
- **No swipe required**: The old horizontal finger swipe has been removed; simply showing the 🤟 pose locks the screen instantly.
- **Single-shot latching**: Locks once immediately; will not spam locks while the hand remains in the pose.
- **3.0-second cooldown**: Prevents immediate accidental re-locking after unlocking the PC.
- **Pinch & Gather Protection**: If a 5-finger gather or brightness pinch is active, screen locking is completely suppressed.
- **Frame boundary validation**: Hands must be cleanly inside the camera frame (all 5 fingertips and wrist within margins).
- Visual feedback: Overlay displays `LOCK 🤟` indicator and top notification banner displays `Workstation Locked!`.

---

## Keyboard shortcuts

Work in the preview window and in the console when running `--no-ui`.

| Key       | Action                                              |
|-----------|-----------------------------------------------------|
| `q`, `ESC`| Quit cleanly                                        |
| `Ctrl+C`  | Also quits cleanly                                  |
| `u`       | Toggle the UI on/off                                |
| `d`       | Toggle the debug panel and verbose logging           |
| `s`       | Toggle the hand skeleton                            |
| `i`       | Invert the movement direction                       |
| `l`       | Toggle lock gesture on/off                           |
| `r`       | Reset all gesture states                            |
| `p`       | **Pause/Resume all gesture recognition** (emergency stop) |
| `h`       | Toggle the keyboard help panel                      |

Closing the preview window also exits.

---

## Configuration

All tunables live in [`config.py`](config.py).

### Brightness Control

| Parameter | Default | What it does |
|---|---|---|
| `MOVEMENT_DEADZONE` | `0.35` | Speed below which nothing changes. **Most important value.** |
| `SENSITIVITY` | `55.0` | How fast brightness responds to movement. |
| `PINCH_START_THRESHOLD` | `0.32` | Distance below which a pinch begins. |
| `PINCH_RELEASE_THRESHOLD` | `0.48` | Distance above which a pinch ends. |
| `PINCH_HOLD_TIME` | `0.15` | Seconds the pinch must be held before it controls. |
| `CONTROL_AXIS` | `"y"` | `"y"` = up/down, `"x"` = left/right. |
| `INVERT_DIRECTION` | `False` | Flip if direction feels backwards. |

### Window Switching

| Parameter | Default | What it does |
|---|---|---|
| `WINDOW_SWITCH_ENABLED` | `True` | Enable/disable the gesture. |
| `WINDOW_SWITCH_MIN_DISTANCE` | `0.6` | Minimum swipe distance (hand-lengths). |
| `WINDOW_SWITCH_MAX_VERTICAL_RATIO` | `0.40` | Straightness requirement. |
| `WINDOW_SWITCH_SWIPE_WINDOW` | `0.8` | Seconds of path history. |
| `WINDOW_SWITCH_COOLDOWN` | `1.5` | Seconds between switches. |

### App Launch (Middle Finger → YouTube)

| Parameter | Default | What it does |
|---|---|---|
| `APP_LAUNCH_ENABLED` | `True` | Enable/disable the gesture. |
| `APP_LAUNCH_HOLD_TIME` | `1.0` | Seconds the gesture must be held. |
| `APP_LAUNCH_COOLDOWN` | `5.0` | Seconds before the gesture can fire again. |

### Disabling gestures from the command line

```bash
python main.py --no-window-switch     # disable window switching
python main.py --no-app-launch        # disable middle-finger launcher
python main.py --no-lock-gesture      # disable screen lock gesture
python main.py --no-spread-gesture    # disable spread-to-100% gesture
```

---

## Architecture

```
finger_brightness/
├── main.py                   Entry point, CLI, frame loop, keyboard input
├── config.py                 All tunables + validation
├── camera.py                 Capture, failure handling, auto-reconnect
├── hand_tracker.py           MediaPipe → pixel landmarks, hand_scale
├── filters.py                One Euro Filter, dt-aware exponential smoothers
│
│   ── Gesture System ──
├── gesture_manager.py        Central gesture coordinator (NEW)
├── gesture_controller.py     Brightness state machine (original, unchanged)
├── finger_state.py           Finger extension/fold detection (NEW)
├── window_switcher.py        Horizontal swipe → window switching (NEW)
├── app_launcher.py           Middle finger → Chrome + YouTube (NEW)
├── lock_gesture.py           Index point + swipe → screen lock
│
│   ── Output & Display ──
├── brightness_controller.py  Windows brightness, worker thread
├── ui.py                     OpenCV overlay rendering
│
│   ── Testing & Support ──
├── selftest.py               23 camera-free gesture logic checks
├── models/                   Downloaded hand_landmarker.task
├── requirements.txt
│   ── Windows setup / autostart helpers ──
├── setup.bat / run.bat / Start.bat / Stop.bat
├── install_autostart.bat / uninstall_autostart.bat
└── README.md
```

### Data flow

```
Camera ──frame──▶ HandTracker ──HandData──▶ GestureManager
                                                │
                                   ┌────────────┼────────────┐
                                   ▼            ▼            ▼
                            Brightness    WindowSwitch   AppLaunch
                            Controller     Detector      Detector
                                   │
                                   └──▶ BrightnessController
                                   │
                                   └──▶ UIRenderer (optional)
```

Each detector owns exactly one gesture. The GestureManager coordinates them,
preventing conflicts and providing a unified result to the main loop.

---

## Troubleshooting

### Gestures

**Brightness drifts while I hold still**
Raise `MOVEMENT_DEADZONE`. Run `--debug` and watch `speed` while holding still.

**Window switching triggers accidentally**
Raise `WINDOW_SWITCH_MIN_DISTANCE` or `WINDOW_SWITCH_COOLDOWN`.

**Middle finger gesture fires too easily**
Raise `APP_LAUNCH_HOLD_TIME` (e.g. to 1.5 or 2.0 seconds).

**A gesture won't stop triggering**
Press `p` to pause all gesture recognition. Press `p` again to resume.
Or press `r` to reset all gesture states.

### Camera

**"Could not open camera index 0"**
Another app is using it, or Windows camera privacy settings are off.
Try `--camera 1`.

### Brightness

**"SIMULATION MODE"**
No controllable display found. Run `python main.py --list-displays`.
Enable DDC/CI on external monitors.

### Performance

**Low FPS**
Try: `--process-width 320`, `--no-ui`, `--model-complexity 0` (default).

### Still stuck

```bash
python main.py --debug --log-file debug.log
```

Reproduce the problem, quit with `q`, and read `debug.log`. Every state
transition, brightness write, and gesture event is recorded there.
