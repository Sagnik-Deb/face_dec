# 🛡️ Institute Face Recognition Security System

A **real-time face recognition security monitoring system** built with Python, OpenCV, and `face_recognition`. Designed for college/university entrance gate surveillance.

---

## ✨ Features

| Feature | Details |
|---|---|
| 🎥 **Live Webcam Feed** | Real-time capture via laptop/USB camera |
| 🟢 **Authorized Detection** | Green bounding box + name + confidence |
| 🔴 **Unauthorized Alert** | Red box + alarm sound + screenshot + CSV log |
| 📋 **Attendance Logging** | Auto-logs authorized persons to `attendance.csv` |
| 👥 **Multi-face Support** | Detects and recognises multiple faces simultaneously |
| ⚡ **FPS Display** | Real-time frames-per-second counter |
| 🌑 **Dark-themed GUI** | Professional Tkinter interface |
| ⚙️ **Live Tolerance Slider** | Adjust recognition sensitivity without restarting |
| 🔄 **Hot-reload Database** | Add new faces and reload without restarting |

---

## 📁 Project Structure

```
face_dec/
├── authorized_faces/      ← Put authorized person images here
├── screenshots/           ← Auto-saved unauthorized snapshots
├── logs/
│   └── security_log.csv  ← Unauthorized detection log
├── alarm.wav              ← Alarm sound (auto-generated)
├── attendance.csv         ← Authorized person attendance
├── config.json            ← Saved settings (auto-created)
├── main.py                ← Main application
├── generate_alarm.py      ← One-time alarm WAV generator
├── requirements.txt       ← Python dependencies
└── README.md
```

---

## 🚀 Installation

### Step 1 — Prerequisites

- Python **3.8 – 3.11** (recommended: 3.10)
- Windows 10/11, macOS 12+, or Ubuntu 20.04+

### Step 2 — Install CMake (required for dlib)

**Windows:**
```powershell
# Option A — pip (easiest)
pip install cmake

# Option B — Chocolatey
choco install cmake
```

**macOS:**
```bash
brew install cmake
```

**Ubuntu/Debian:**
```bash
sudo apt-get install cmake
```

### Step 3 — Install dlib (pre-built wheel, Windows)

> Skip this step on macOS/Linux — dlib installs automatically.

```powershell
# Python 3.10 wheel (no Visual C++ Build Tools needed)
pip install dlib-binary
```

If `dlib-binary` is unavailable for your Python version, install
[Visual Studio Build Tools](https://visualstudio.microsoft.com/visual-cpp-build-tools/)
and then `pip install dlib`.

### Step 4 — Install Python dependencies

```powershell
pip install -r requirements.txt
```

### Step 5 — Generate the alarm sound

```powershell
python generate_alarm.py
```

This creates `alarm.wav` using only Python's standard library.

---

## 🖼️ Adding Authorized Faces

1. Open the `authorized_faces/` folder.
2. Add clear, front-facing photos. **One face per image.**
3. Name each file using the format:

   ```
   Firstname_Lastname_ID.jpg
   ```

   Examples:
   ```
   Alice_Smith_FAC001.jpg
   Bob_Jones_STU042.png
   Carol_Staff_STF007.jpeg
   ```

   - The **last underscore-separated segment** becomes the ID.
   - Everything before it becomes the display name.
   - Spaces in names: use underscores (`John_Doe` → "John Doe").

4. Click **🔄 Reload Face Database** in the GUI (no restart needed).

> **Tips for best accuracy:**
> - Use well-lit, high-resolution photos (≥ 400×400 px).
> - Frontal face, minimal occlusion.
> - One image per person is enough; multiple angles improve accuracy.

---

## ▶️ Running the System

### GUI mode (default)

```powershell
python main.py
```

### Headless mode (OpenCV window only, no Tkinter)

```powershell
python main.py --headless
```

Press **`Q`** in either mode to stop.

---

## ⚙️ Configuration

Settings are saved automatically to `config.json`. You can also edit it manually:

```json
{
  "tolerance": 0.50,
  "resize_factor": 0.25,
  "alarm_cooldown": 10,
  "unknown_threshold": 5,
  "camera_index": 0
}
```

| Key | Default | Description |
|---|---|---|
| `tolerance` | `0.50` | Match threshold (lower = stricter). Range: 0.3–0.7 |
| `resize_factor` | `0.25` | Frame scale for recognition (smaller = faster) |
| `alarm_cooldown` | `10` | Seconds between repeated alarms for same unknown |
| `unknown_threshold` | `5` | Consecutive frames before alarm triggers |
| `camera_index` | `0` | Webcam device index (0 = default camera) |

---

## 📊 Log Files

### `attendance.csv`
```
Date,Time,Name,ID,Status
2024-01-15,09:03:22,Alice Smith,FAC001,Present
```

### `logs/security_log.csv`
```
Date,Time,Person Status,Image Path
2024-01-15,09:05:11,Unauthorized Person,screenshots/unauthorized_20240115_090511.jpg
```

---

## 🔧 Troubleshooting

| Problem | Solution |
|---|---|
| **Camera not opening** | Check `camera_index` in config.json. Try `0`, `1`, or `2`. |
| **`dlib` build fails** | Use `pip install dlib-binary` (Windows) or install CMake first. |
| **Low FPS** | Reduce `resize_factor` to `0.2` or `0.15`. Increase `PROCESS_EVERY_N` in `main.py`. |
| **Too many false alarms** | Lower `tolerance` (e.g., `0.45`) or raise `unknown_threshold`. |
| **No faces detected** | Improve lighting; ensure images are frontal and clear. |
| **`No face detected` on load** | The image may have no detectable face. Use a clear, well-lit photo. |
| **Alarm doesn't play** | Run `python generate_alarm.py` to create `alarm.wav`. |

---

## 🏛️ Architecture Overview

```
main.py
├── FaceDatabase        — Loads & encodes authorized faces
├── RecognitionEngine   — Background thread: capture → detect → identify
│   ├── AlarmPlayer     — Non-blocking alarm sound
│   └── EventLogger     — CSV logging
└── SecurityGUI         — Tkinter dark-themed interface
    ├── Stats panel      — Live FPS / face counts
    ├── Controls panel   — Start/Stop/Reload buttons + tolerance slider
    └── Log panel        — Scrollable security event feed
```

---

## 📜 License

This project is provided for educational and institutional use.

---

*Built with ❤️ using Python • OpenCV • face_recognition • Tkinter*
