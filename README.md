# Finger-Gesture Brightness Controller

Control your screen brightness by pinching your thumb and index finger together
and moving your hand up or down in front of your webcam.

The design goal that shaped everything here: **when your fingers stop moving,
the brightness stops changing.** Brightness is driven by *movement*, never by
the mere fact that a pinch is being held.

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

opens the preview window so you can try it. To have it start hidden at every
login without you ever launching it, see
[Run it automatically at login](#run-it-automatically-at-login).

> **Verified on this machine** (Windows 11, Python 3.14, MediaPipe 1.0.1):
> `--self-test` prints `13/13 passed`, and `--check` detects the laptop panel
> and confirms brightness is controllable. The self-test needs no webcam and is
> the fastest way to confirm the gesture logic on any machine:
>
> ```bash
> python main.py --self-test
> ```
>
> It drives the entire gesture pipeline with synthetic hand data and checks
> each failure mode in [What can go wrong](#what-can-go-wrong-and-why-it-doesnt).
> `--check` goes one step further and also probes the tracker and the
> brightness backend, still without opening the camera:
>
> ```bash
> python main.py --check
> ```

---

## Table of contents

- [Installation](#installation)
- [Running it](#running-it)
- [Run it automatically at login](#run-it-automatically-at-login)
- [How the gesture works](#how-the-gesture-works)
- [Keyboard shortcuts](#keyboard-shortcuts)
- [Calibrating and tuning](#calibrating-and-tuning)
- [The parameters that matter](#the-parameters-that-matter)
- [How brightness is actually changed](#how-brightness-is-actually-changed)
- [What can go wrong, and why it doesn't](#what-can-go-wrong-and-why-it-doesnt)
- [Command-line reference](#command-line-reference)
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

**1. Install 64-bit Python.** Any of **3.10 – 3.14** works. pip picks the right
MediaPipe automatically (see [Which MediaPipe you get](#which-mediapipe-you-get)
below). Download from <https://www.python.org/downloads/windows/> and tick
**"Add python.exe to PATH"**, or `winget install --id Python.Python.3.12`.
Confirm you have 64-bit Python:

```bash
python -c "import sys; print(sys.version, sys.maxsize > 2**32)"
```

The second value must be `True`.

**2. Create a virtual environment and install the dependencies:**

```bash
python -m venv .venv
```

```bash
.venv\Scripts\activate
```

```bash
pip install -r requirements.txt
```

The first install pulls down roughly 200 MB (MediaPipe and OpenCV are large).

**3. Verify without a camera:**

```bash
python main.py --check
```

This validates the config, loads the hand tracker (downloading the model on
first run), and probes the brightness backend — all without opening the webcam.
To see exactly what your machine can control:

```bash
python main.py --list-displays
```

If a display shows `brightness : unreadable`, it cannot be controlled — see
[Troubleshooting](#troubleshooting).

### Which MediaPipe you get

The hand tracker has **two backends** and picks one automatically at startup:

- On **Python 3.13/3.14** pip installs **MediaPipe 1.x**, which exposes only the
  newer *Tasks* API and needs a ~7.5 MB model file, `hand_landmarker.task`. The
  app downloads it once into `models/` and reuses it forever after. `--check`
  and the first real run trigger the download; it needs a network connection
  that one time only.
- On **Python 3.10 – 3.12** you may instead get **MediaPipe 0.10.x**, whose
  legacy `solutions.hands` model is bundled in the wheel — no download.

You do not normally need to care which one is active; the log line at startup
tells you (`Hand tracking via mediapipe.tasks ...` or `... legacy solutions`).
To force one, use `--tracker-api {auto,tasks,legacy}`. To point at a
pre-downloaded model instead of fetching it, use `--model-path PATH`, and
`--no-download` makes a missing model a hard error rather than a download.

---

## Running it

```bash
python main.py
```

A preview window opens. Pinch your thumb and index finger together, hold for a
moment until the marker turns green, then move your hand up to brighten and down
to dim. Release the pinch to stop. Press `q` to quit.

Other useful invocations:

```bash
python main.py --debug
```

```bash
python main.py --dry-run --debug
```

```bash
python main.py --no-ui
```

`--dry-run` runs the whole pipeline but never touches your display — the right
way to experiment with tuning. `--no-ui` is the performance mode: no window, no
drawing, just a one-line console status.

---

## Run it automatically at login

You can have the controller start **hidden, by itself, at every login**, so you
never launch it manually.

**Install it:**

```bash
install_autostart.bat
```

This drops a shortcut in your personal Startup folder that runs
`pythonw.exe main.py --background` — no console window, no taskbar entry. It
takes effect at your **next login** (the script also offers to start it
immediately). To remove it:

```bash
uninstall_autostart.bat
```

To start or stop the background instance **right now** without logging out:

```bash
Start.bat
```

```bash
Stop.bat
```

`Stop.bat` asks the running instance to shut down cleanly (via a stop-flag file
it polls), releasing the camera, and only force-kills as a fallback. It targets
just this project's process, so other Python programs are left alone.

### Two things to know

- **The webcam is exclusive.** While the controller runs, it holds the camera,
  so Zoom, Teams, and the Camera app **cannot use it at the same time**. Run
  `Stop.bat` (or `uninstall_autostart.bat`) before a video call, then start it
  again afterwards. This is the main reason "always-on" is a deliberate choice,
  not a default.
- **It follows this folder.** The Startup shortcut points at this exact
  directory. If you move or rename the folder, re-run `install_autostart.bat`
  from the new location to refresh it.

### Why a Startup shortcut, and not a `.exe` or a scheduled task

Two Windows realities on this machine shaped this:

- **A bundled `.exe` is blocked.** Packaging the app with PyInstaller produces an
  *unsigned* executable, and this laptop has **Smart App Control** enabled, which
  refuses to run unsigned executables (*"blocked by your organization's Device
  Guard policy"*). Smart App Control cannot be re-enabled once turned off, so
  disabling it is not a reasonable trade for one small tool. Running through the
  already-signed `pythonw.exe` sidesteps this entirely.
- **A scheduled task needs admin here.** Registering a Task Scheduler job in the
  root folder returned *Access is denied* for the normal user account (both via
  `schtasks` and PowerShell). The user Startup folder needs no elevation, runs
  in your desktop session (which is required to reach the camera and the
  display), and is trivial to inspect and remove.

---

## How the gesture works

```
        IDLE ──pinch──▶ PINCH_DETECTED ──held long enough──▶ CONTROLLING
                              │                                │    ▲
                         released                       stopped │    │ moved
                              │                                ▼    │
                              ▼                            NO_MOVEMENT
                            IDLE  ◀──brief flash── PINCH_RELEASED ◀──┘
```

1. **Pinch to arm.** Bring thumb and index together. This *arms* the control; it
   does not change brightness by itself. A dwell time (`PINCH_HOLD_TIME`) must
   elapse first, so brushing your fingers together in passing does nothing.
2. **Move to change.** Once armed, moving the pinched pair up brightens and down
   dims. The rate is proportional to how fast you move.
3. **Stop to hold.** Stop moving and the brightness stops instantly. The state
   shows `Holding`. Move again and it resumes — no need to re-pinch.
4. **Release to finish.** Separate your fingers past `PINCH_RELEASE_THRESHOLD`.
5. **Spread to snap bright.** Open thumb and index to (near) maximum separation
   and hold briefly to jump straight to 100%. This fires **exactly once** per
   spread — holding your hand open does not ratchet brightness upward. It
   re-arms only after your fingers come back together.

Brightness changes **only** in the `CONTROLLING` state. Every other state,
including `NO_MOVEMENT`, emits a delta of exactly `0.0`.

### The delta calculation

This is the heart of it. Per frame:

```python
if state is not CONTROLLING:      return 0.0
if motion_baseline_just_reset:    return 0.0
if depth_guard_active:            return 0.0

excess = speed - MOVEMENT_DEADZONE
if excess <= 0.0:                 return 0.0

rate  = min(excess * SENSITIVITY, MAX_BRIGHTNESS_RATE)
delta = sign(signed_velocity) * rate * dt
```

`speed` is the magnitude of the pinch midpoint's velocity, measured in
**hand-lengths per second**. A stationary hand has zero displacement, therefore
zero velocity, therefore `excess <= 0`, therefore a delta of exactly zero.
There is no per-frame constant anywhere in the program — `brightness += step`
while pinching does not exist here.

Two details worth knowing:

- **The midpoint, not a fingertip.** Velocity is measured at the midpoint of the
  thumb-index pair. A pinch that closes symmetrically moves both tips toward
  each other but leaves the midpoint still, so opening and closing your fingers
  does not itself register as movement.
- **Soft dead zone.** The dead zone is *subtracted* from the speed rather than
  used as an on/off gate. Crossing the threshold therefore produces no sudden
  step in response, which is what stops the value hunting around a target.

---

## Keyboard shortcuts

Work in the preview window, and in the console when running `--no-ui`.

| Key       | Action                                              |
|-----------|-----------------------------------------------------|
| `q`, `ESC`| Quit cleanly                                        |
| `Ctrl+C`  | Also quits cleanly (handled, not a stack trace)     |
| `u`       | Toggle the UI on/off (switch to performance mode live) |
| `d`       | Toggle the debug panel and verbose logging          |
| `s`       | Toggle the hand skeleton                            |
| `i`       | Invert the movement direction                       |
| `r`       | Reset the gesture state machine                     |
| `h`       | Toggle the keyboard help panel                      |

Closing the preview window also exits.

---

## Calibrating and tuning

Run with `--debug` and watch the panel in the bottom-left. It shows the exact
numbers the decisions are made from:

```
thumb         312.4,  188.7
index         341.9,  201.2
wrist         318.0,  352.6
hand scale      148.3 px
dist raw         32.1 px
dist norm        0.216  (start<0.32 rel>0.48)
pinch        YES
state        CONTROLLING
vel x         +0.041 hand/s
vel y         -0.885 hand/s
vel signed    +0.885  (deadzone 0.35)
speed          0.885
scale rate     0.062
delta         +0.981 %
target          61.42 %
applied         61.05 %
hw writes          14
axis/invert  y / False
```

### Step 1 — calibrate the pinch thresholds

Watch `dist norm` while you:

- **touch your thumb and index together** — note the value (typically ~0.15-0.25)
- **hold them a comfortable "not pinching" distance apart** — note it (~0.6-0.9)
- **spread them as wide as they go** — note it (~1.2-1.4)

Then set, in `config.py`:

- `PINCH_START_THRESHOLD` a little above your touching value
- `PINCH_RELEASE_THRESHOLD` clearly above that, but below your resting value
- `SPREAD_START_THRESHOLD` a little below your maximum spread
- `SPREAD_RELEASE_THRESHOLD` between the release and spread thresholds

The required ordering is enforced at startup:

```
PINCH_START < PINCH_RELEASE < SPREAD_RELEASE < SPREAD_START
```

Violate it and the app refuses to start with an explanation rather than
misbehaving later.

### Step 2 — calibrate the dead zone

Pinch, hold as still as you naturally can, and watch `speed`. Whatever it peaks
at is your noise floor. Set `MOVEMENT_DEADZONE` to roughly **1.5x** that peak.

Then confirm: `delta` must read `+0.000` the whole time you hold still. If it
doesn't, raise the dead zone.

### Step 3 — calibrate sensitivity

Make the movement you consider "a normal adjustment" and read `vel signed`.
Then:

```
SENSITIVITY  ~=  desired_percent_change / (velocity - deadzone) / duration_seconds
```

In practice: raise `SENSITIVITY` if the gesture feels sluggish, lower it if
small movements overshoot. Test with `--sensitivity 80` on the command line
before editing the file.

### Step 4 — direction

If up dims instead of brightening, press `i`, or add `--invert`, or set
`INVERT_DIRECTION = True`.

You can override any of these without editing `config.py`:

```bash
python main.py --debug --dry-run --sensitivity 80 --deadzone 0.5 --pinch-start 0.28
```

---

## The parameters that matter

All of these live in a clearly marked block at the top of
[`config.py`](config.py).

### The five you will actually touch

| Parameter | Default | What it does |
|---|---|---|
| `MOVEMENT_DEADZONE` | `0.35` | Movement slower than this (hand-lengths/sec) counts as "not moving" and produces **no change**. **The single most important value.** Raise it if brightness drifts while you hold still. |
| `SENSITIVITY` | `55.0` | Brightness percent per hand-length/sec of movement, per second. Raise for a snappier gesture, lower for finer control. |
| `PINCH_START_THRESHOLD` | `0.32` | Normalized thumb-index distance below which a pinch begins. |
| `PINCH_RELEASE_THRESHOLD` | `0.48` | Normalized distance above which the pinch ends. **Must be larger than the start threshold** — that gap is the hysteresis that stops the pinch flickering. |
| `PINCH_HOLD_TIME` | `0.15` | Seconds the pinch must be held before it controls anything. This is what makes accidental pinches harmless. Raise to `0.3` if you trigger it by accident. |

### Movement and mapping

| Parameter | Default | What it does |
|---|---|---|
| `CONTROL_AXIS` | `"y"` | `"y"` = up/down, `"x"` = left/right. |
| `INVERT_DIRECTION` | `False` | Flip if the direction feels backwards. |
| `MOVEMENT_STOP_RATIO` | `0.6` | Hysteresis on the moving/stationary decision: motion must exceed the dead zone to start, and fall below `deadzone * 0.6` to stop. Prevents flicker between `Controlling` and `Holding`. |
| `MAX_BRIGHTNESS_RATE` | `90.0` | Hard ceiling on percent-per-second. A violent hand movement cannot produce a violent brightness jump. |
| `DEPTH_GUARD_ENABLED` | `True` | Ignores movement during frames where the hand's apparent *size* is changing fast — the signature of moving toward or away from the camera. |
| `DEPTH_GUARD_THRESHOLD` | `1.0` | Relative hand-size change per second that trips the guard. Raise toward `5.0` to effectively disable it. |

### Noise filtering

| Parameter | Default | What it does |
|---|---|---|
| `FILTER_TYPE` | `"oneeuro"` | `"oneeuro"`, `"ema"` or `"none"`. The One Euro Filter smooths hard when your hand is nearly still (where jitter is visible and latency isn't) and backs off when it moves fast (where latency is visible and jitter isn't). This is the right trade-off for interactive input; leave it. |
| `ONE_EURO_MIN_CUTOFF` | `1.4` | Lower = smoother when still, but laggier. |
| `ONE_EURO_BETA` | `0.02` | Higher = less lag when moving fast. |
| `VELOCITY_SMOOTHING_TAU` | `0.08` | Seconds. Smoothing on the velocity itself. Larger = steadier but laggier response. |
| `DISTANCE_SMOOTHING_TAU` | `0.05` | Smoothing on the normalized pinch distance. |
| `SCALE_SMOOTHING_TAU` | `0.25` | Smoothing on the hand-size reference. Deliberately slow — this value should reflect where your hand is, not how your fingers are posed. |

### Brightness output

| Parameter | Default | What it does |
|---|---|---|
| `MIN_BRIGHTNESS` / `MAX_BRIGHTNESS` | `10` / `100` | The usable range. A floor of 10 stops you gesturing your screen to black and losing the ability to see what you are doing. |
| `BRIGHTNESS_SMOOTHING_TAU` | `0.10` | Seconds. How softly the applied value chases the gesture's target. |
| `MAX_APPLIED_RATE` | `120.0` | Percent per second ceiling on the applied ramp. |
| `BRIGHTNESS_MIN_STEP` | `1.0` | Skip hardware writes smaller than this, unless the value has settled. |
| `BRIGHTNESS_WRITE_INTERVAL` | `0.06` | Minimum seconds between hardware writes. Raise to `0.15` if a slow DDC/CI monitor is hurting your frame rate. |

### Performance

| Parameter | Default | What it does |
|---|---|---|
| `PROCESS_WIDTH` | `480` | Frames are downscaled to this width **for detection only**; the preview stays at full capture resolution. The biggest single performance lever. Try `320` on a slow machine. |
| `MODEL_COMPLEXITY` | `0` | `0` = fast, `1` = more accurate and noticeably slower. `0` is plenty for fingertips. |
| `CAMERA_WIDTH` / `CAMERA_HEIGHT` | `640` / `480` | Capture resolution. Going higher costs CPU and buys nothing for this task. |
| `MAX_NUM_HANDS` | `1` | One hand is faster and removes any ambiguity about which hand is in charge. |
| `SHOW_UI` | `True` | Set `False` (or pass `--no-ui`, or press `u`) for performance mode. The UI is pure presentation — disabling it changes nothing about how the controller behaves. |

### Safety

| Parameter | Default | What it does |
|---|---|---|
| `HAND_LOST_GRACE` | `0.20` | Seconds. **Brightness changes stop on the very frame the hand disappears, unconditionally.** This value only controls how long to wait before *also* wiping the gesture state, so a single dropped detection frame does not force you to re-pinch. |
| `MIN_DELTA_TIME` / `MAX_DELTA_TIME` | `1/240` / `0.20` | `dt` is clamped to this range, so a stalled frame cannot produce an enormous velocity or an enormous brightness step. |

---

## How brightness is actually changed

### The method: `screen-brightness-control`

It is the most reliable option available from Python on Windows because it
covers both mechanisms real machines use, and picks the right one per display:

- **WMI** (`WmiMonitorBrightnessMethods`) for built-in laptop and tablet panels.
  Fast, needs no admin rights, and works on essentially every laptop that has a
  brightness slider in Windows Settings.
- **DDC/CI** over the `dxva2` API for external monitors on HDMI/DP/DVI. This
  talks to the monitor's own brightness control, the same one its physical OSD
  buttons drive.

The alternatives were considered and rejected: raw WMI alone cannot touch
external monitors; the gamma-ramp trick (`SetDeviceGammaRamp`) only fakes
brightness by washing out the image and does not change the actual backlight;
and Win32 `SetMonitorBrightness` requires you to hand-roll the whole monitor
enumeration that this library already does correctly.

### Limitations — please read

- **DDC/CI must be supported *and enabled* by the monitor.** Many cheap panels
  ship with it off, and most USB-C docks, KVMs, and adapter chains silently
  break it.
- **DDC/CI writes are slow: 50-500 ms each.** That is why every write here
  happens on a background thread, keeping only the newest value. Without that,
  the video loop would stall on every brightness change.
- **Some desktops with a discrete GPU expose nothing controllable at all.**
- **Brightness is integer percent, 0-100.** Some monitors quantise further, in
  steps of 5 or 10, so the value you read back may not match what you set.
- **A sleeping external monitor fails writes** until it wakes. A display that
  fails `BRIGHTNESS_FAILURE_LIMIT` times in a row is disabled, so one dead
  monitor cannot cost hundreds of milliseconds on every frame.
- **Multiple monitors are all set to the same value** by default. Use
  `--display <index or name>` to control just one.

If nothing controllable is found, the app **does not crash**. It drops into
simulation mode: the gesture pipeline and UI keep working, an amber banner says
so, and the intended brightness is logged instead of applied. That means you can
develop and tune on any machine.

### The three-stage pipeline

```
target   ── what the gesture asked for. Jumps freely, clamped to [MIN, MAX].
applied  ── chases `target`, rate-limited and smoothed. This is what you see.
hardware ── `applied` rounded to an integer, written on a worker thread at most
            once every BRIGHTNESS_WRITE_INTERVAL seconds, newest value wins.
```

The separation is what keeps the motion smooth without ever making the video
loop wait on the display. A `SETTLE_TIME` path guarantees the final resting
value still lands exactly, even though intermediate sub-`MIN_STEP` changes are
skipped.

One non-obvious detail: WMI requires COM to be initialised on the calling
thread, so the writer thread calls `pythoncom.CoInitialize()` before its first
write. Without that, brightness writes from that thread fail on laptop panels
with an obscure error.

---

## What can go wrong, and why it doesn't

Each of these is checked by `python main.py --self-test`.

| Failure mode | Why it can't happen here |
|---|---|
| **Brightness drifts while fingers are held still** | Brightness is driven by a velocity computed as `(position_now - position_prev) / hand_scale / dt`, with a dead zone. Zero displacement gives exactly zero delta. There is no per-frame constant in the program. |
| **Tracking jitter changes brightness** | One Euro Filter on all 21 landmarks, plus a smoothed velocity, plus the dead zone. Measured jitter amplitude sits around `0.06` hand-lengths/sec against a `0.35` dead zone. |
| **Pinch state flickers on and off** | Separate start (`0.32`) and release (`0.48`) thresholds. A distance between them never changes the latch, whichever side it came from. |
| **Moving your hand closer to the camera changes brightness** | Every measurement is normalized by the hand's own size, so it is scale-free. A depth guard additionally suppresses control on frames where apparent hand size is changing fast. |
| **Hand disappears but brightness keeps changing** | `HandData.detected == False` returns a zero delta on that very frame and clears the velocity baseline, so no last-known movement is carried over. State resets to `IDLE` after the grace period. |
| **Brightness jumps too quickly** | `MAX_BRIGHTNESS_RATE` caps the target's rate of change; `MAX_APPLIED_RATE` and `BRIGHTNESS_SMOOTHING_TAU` cap and smooth the applied ramp; `dt` is clamped so a frame stall cannot produce a huge step. |
| **Oscillation / hunting around a value** | The dead zone is subtracted rather than gated, so response is continuous across the threshold. Movement hysteresis (`MOVEMENT_STOP_RATIO`) gives a distinct `NO_MOVEMENT` state that emits zero. |
| **Different hand sizes behave differently** | The reference length is `max(wrist→middle-knuckle, index-knuckle→pinky-knuckle)`, smoothed. Velocity is in hand-lengths/sec, so a child's hand and an adult's produce identical results. |
| **Accidental pinch triggers a change** | `PINCH_HOLD_TIME` dwell, plus the motion baseline is reset when the pinch arms — so the movement of *forming* the pinch is discarded, not applied. |
| **Direction feels reversed** | `INVERT_DIRECTION`, `--invert`, or the `i` key at runtime. |

Two more subtleties handled along the way:

- **Aspect-ratio distortion.** MediaPipe returns `x` normalized to frame width
  and `y` to frame height. On a 640x480 frame those axes have different scales,
  so `sqrt(dx² + dy²)` computed on normalized values is stretched vertically by
  4/3. All landmarks are converted to pixels before any distance maths.
- **Phantom velocity spikes.** Whenever the motion baseline is re-established —
  arming a pinch, re-acquiring a lost hand, releasing — the first frame is
  explicitly forced to a delta of `0.0` rather than trusting a velocity computed
  across a discontinuity.

---

## Command-line reference

```
python main.py [options]
```

**Camera**

| Flag | Meaning |
|---|---|
| `--camera N` | Camera index. Try `1`, `2` if `0` is the wrong device. |
| `--width N`, `--height N` | Capture resolution. |
| `--fps N` | Requested capture frame rate. |
| `--process-width N` | Width frames are downscaled to for detection. |
| `--no-mirror` | Do not flip the preview horizontally. |

**Tracking**

| Flag | Meaning |
|---|---|
| `--detection-confidence F` | Confidence needed to first find a hand. |
| `--tracking-confidence F` | Confidence needed to keep tracking it. |
| `--model-complexity {0,1}` | `0` = fast, `1` = accurate. Legacy (MediaPipe 0.10.x) backend only. |
| `--tracker-api {auto,tasks,legacy}` | Force a hand-tracking backend. `auto` (default) prefers whichever is installed. |
| `--model-path PATH` | Use a specific `hand_landmarker.task` instead of the cached/downloaded one (Tasks backend). |
| `--no-download` | Never fetch the model; a missing model becomes an error instead. |
| `--filter {oneeuro,ema,none}` | Landmark noise filter. |

**Gesture**

| Flag | Meaning |
|---|---|
| `--sensitivity F` | Brightness percent per hand-length of movement. |
| `--deadzone F` | Movement dead zone, hand-lengths per second. |
| `--pinch-start F`, `--pinch-release F` | Pinch hysteresis thresholds. |
| `--hold-time F` | Seconds a pinch must be held before it controls. |
| `--axis {x,y}` | Which movement axis controls brightness. |
| `--invert` | Reverse the direction. |
| `--no-spread-gesture` | Disable the "max spread jumps to bright" gesture. |

**Brightness**

| Flag | Meaning |
|---|---|
| `--display ID` | Monitor index or name substring. Default: every controllable display. |
| `--min-brightness F`, `--max-brightness F` | Clamp the usable range. |
| `--dry-run` | Simulate; never touch the actual display. |

**Interface**

| Flag | Meaning |
|---|---|
| `--no-ui` | Performance mode: no window, no drawing. |
| `--debug` | Verbose logging plus the on-screen tuning panel. |
| `--no-skeleton` | Draw only the thumb and index markers. |
| `--log-file PATH` | Also write logs to a file. |
| `--background` | Headless always-on mode: no UI, no console I/O, logs to a file, and watches for a stop signal. Used by the autostart shortcut. |
| `--stop` | Signal a running `--background` instance to shut down cleanly, then exit. |
| `--check` | Validate config, load the tracker, and probe the brightness backend, then exit. No camera. |
| `--list-displays` | Print controllable displays and exit. |
| `--self-test` | Run the gesture logic checks and exit. No camera needed. |

---

## Architecture

```
finger_brightness/
├── main.py                   Entry point, CLI, frame loop, keyboard input
├── config.py                 All tunables + validation. Start here.
├── camera.py                 Capture, failure handling, auto-reconnect
├── hand_tracker.py           MediaPipe -> pixel landmarks, hand_scale,
│                             normalized_distance. Dual backend: Tasks (1.x)
│                             or legacy solutions (0.10.x), auto-selected.
├── filters.py                One Euro Filter, dt-aware exponential smoothers
├── gesture_controller.py     The state machine. Decides *whether* and *how much*.
├── brightness_controller.py  Windows brightness, worker thread, rate limiting
├── ui.py                     OpenCV overlay. Pure presentation.
├── selftest.py               13 camera-free checks of the gesture logic
├── models/                   Downloaded hand_landmarker.task (Tasks backend)
├── requirements.txt
│   ── Windows setup / autostart helpers ──
├── setup.bat                 Create .venv, install deps, self-check
├── run.bat                   Run in the foreground with the preview window
├── Start.bat / Stop.bat      Start / cleanly stop the hidden background instance
├── install_autostart.bat     Add a hidden Startup-folder launcher (no admin)
├── uninstall_autostart.bat   Remove it and stop any running instance
├── autostart_shortcut.ps1    Creates/removes the Startup shortcut
└── README.md
```

Data flow, one direction only:

```
Camera ──frame──▶ HandTracker ──HandData──▶ GestureController ──GestureResult──▶ BrightnessController
                                                    │
                                                    └──▶ UIRenderer (optional, read-only)
```

Each stage owns exactly one job and none of them reach backwards. That is what
makes `--self-test` possible: `GestureController` only ever sees a `HandData`
struct, so synthetic hands drive it just as well as a real camera does.

`filters.py`, `camera.py` and `selftest.py` are additions beyond the originally
sketched layout. Filtering was worth isolating because it is the least obvious
code in the project and wants testing on its own; camera reconnection turned out
to need real state; and the self-test is the only way to verify the gesture
behaviour without hardware.

---

## Troubleshooting

### Installation

**`ERROR: Could not find a version that satisfies the requirement mediapipe`**
Almost always **32-bit Python** (MediaPipe ships 64-bit wheels only), or a
Python version newer than any released MediaPipe wheel. Confirm 64-bit:

```bash
python -c "import sys; print(sys.version, sys.maxsize > 2**32)"
```

You want `True` for the second value. Python 3.10 – 3.14 are all fine.

**`ImportError: numpy.core.multiarray failed to import`**
A numpy/MediaPipe mismatch. MediaPipe **1.x wants numpy 2.x** (what
`requirements.txt` installs); only the old **0.10.x** line needs `numpy<2`.
Recreate the venv cleanly rather than forcing a numpy version:

```bash
pip install -r requirements.txt --force-reinstall
```

**`Could not obtain the hand model` / download failures**
The Tasks backend (MediaPipe 1.x) needs `hand_landmarker.task`. On first run the
app downloads it to `models/`. If you are offline or behind a proxy, download it
manually from the URL printed in the error and pass `--model-path` to it, or run
once on a connected network. A truncated download is detected and rejected, so
just re-running usually fixes a half-finished file.

**`ModuleNotFoundError: No module named 'pythoncom'`**
`pip install pywin32`. Brightness writes on laptop panels need it.

### Camera

**"Could not open camera index 0"**
In order of likelihood: another app is using it (Zoom, Teams, the Camera app,
OBS); Windows Settings → Privacy & security → Camera → *Let desktop apps access
your camera* is off; the index is wrong (try `--camera 1`); a USB webcam needs
replugging.

**The window opens but the image is black**
Some cameras need a moment to expose. If it stays black, another app has the
device open in exclusive mode.

**"CAMERA DISCONNECTED" banner**
The camera stopped delivering frames. The app retries every 1.5 seconds by
itself and recovers automatically — the gesture resets to `IDLE` and brightness
stops changing while it is gone.

### Brightness

**"SIMULATION MODE - no display is being changed"**
Nothing controllable was found. Run `python main.py --list-displays`. If your
external monitor shows `unreadable`, enable **DDC/CI** in the monitor's own OSD
menu (often under *Setup*, *Others*, or *OSD*). Connect the monitor directly to
the GPU rather than through a dock, KVM, or USB-C hub — those very often break
DDC/CI. If a laptop panel shows `unreadable`, confirm Windows Settings itself
has a brightness slider; if it doesn't, the panel has no software control and
this cannot work.

**Brightness changes are laggy or in visible steps**
DDC/CI is slow, and some monitors quantise to steps of 5 or 10. Try
`--display <your laptop panel>` to control only the fast one, or raise
`BRIGHTNESS_WRITE_INTERVAL` to `0.15` so fewer slow writes are attempted.

**Brightness snaps to 100% unexpectedly**
That is the spread gesture. Disable it with `--no-spread-gesture`, or raise
`SPREAD_START_THRESHOLD`.

### Gesture

**Brightness drifts while I hold still**
Raise `MOVEMENT_DEADZONE`. Run `--debug`, hold as still as you can, note the
peak `speed`, and set the dead zone to about 1.5x that. `delta` should read
`+0.000` the entire time.

**The pinch is not detected**
Run `--debug` and watch `dist norm` while touching your fingers. If it never
goes below `0.32`, raise `PINCH_START_THRESHOLD` toward that value. Also check
the lighting — MediaPipe needs a reasonably lit, unobstructed hand, and a
side-on hand can hide the fingertips.

**The pinch keeps dropping out mid-gesture**
Raise `PINCH_RELEASE_THRESHOLD`. Keep your palm facing the camera; when the hand
rotates edge-on, the apparent thumb-index distance grows even though your
fingers haven't moved.

**Brightness responds too strongly / too weakly**
Adjust `SENSITIVITY`. Test on the command line first:
`--sensitivity 80 --dry-run --debug`.

**Direction is backwards**
Press `i`, or use `--invert`, or set `INVERT_DIRECTION = True`.

**I trigger it by accident**
Raise `PINCH_HOLD_TIME` from `0.15` to `0.3`.

**Moving my hand toward the camera changes brightness slightly**
Lower `DEPTH_GUARD_THRESHOLD` from `1.0` toward `0.5`. Note this also makes the
guard more likely to suppress genuine movement, so go in small steps.

### Performance

**Low FPS**
In order of effect: `--process-width 320`; `--no-ui` (or press `u`);
`--model-complexity 0` (already the default); `--width 640 --height 480`
(already the default). Check with `--debug` whether `hw writes` is climbing
fast — if so, a slow DDC/CI monitor is the bottleneck, so raise
`BRIGHTNESS_WRITE_INTERVAL`.

**High CPU with no hand in frame**
MediaPipe runs its full detector every frame until it finds a hand, which costs
more than tracking one. This is expected.

### Startup

**"Invalid configuration:" followed by a list**
`config.py` has inconsistent values. The message names the exact constraint. The
usual cause is threshold ordering:
`PINCH_START < PINCH_RELEASE < SPREAD_RELEASE < SPREAD_START`.

### Still stuck

```bash
python main.py --debug --log-file debug.log
```

Reproduce the problem, quit with `q`, and read `debug.log`. Every state
transition, brightness write, and backend decision is recorded there.
