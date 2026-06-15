"""
===========================================================================
  FACE RECOGNITION SECURITY SYSTEM
  Institute Security Monitoring System  —  v3.0
===========================================================================
  Stack  : Python 3.14 · opencv-contrib-python · NumPy · Tkinter · Pillow
  Engine : OpenCV LBPH Face Recognizer  (no dlib, no TensorFlow needed)
  
  LBPH (Local Binary Patterns Histograms) is a robust, real-time face
  recognition algorithm built directly into OpenCV. It encodes every
  authorized face and compares live detections against that database.

  Detection  : Haar Cascade (frontal + profile faces)
  Recognition: cv2.face.LBPHFaceRecognizer
  
  Filename format for authorized images:
      Firstname_Lastname_ID.jpg   →  "Firstname Lastname"  /  "ID"
===========================================================================
"""

import cv2
import numpy as np
import os
import csv
import sys
import time
import threading
import tkinter as tk
from tkinter import ttk, scrolledtext
from datetime import datetime
from PIL import Image, ImageTk
import subprocess
import platform
import json

# ─────────────────────────────────────────────────────────────────────────────
#  PATHS
# ─────────────────────────────────────────────────────────────────────────────
BASE_DIR         = os.path.dirname(os.path.abspath(__file__))
AUTHORIZED_DIR   = os.path.join(BASE_DIR, "authorized_faces")
SCREENSHOTS_DIR  = os.path.join(BASE_DIR, "screenshots")
LOGS_DIR         = os.path.join(BASE_DIR, "logs")
ALARM_FILE       = os.path.join(BASE_DIR, "alarm.wav")
ATTENDANCE_CSV   = os.path.join(BASE_DIR, "attendance.csv")
SECURITY_LOG_CSV = os.path.join(LOGS_DIR, "security_log.csv")
CONFIG_FILE      = os.path.join(BASE_DIR, "config.json")

# ─────────────────────────────────────────────────────────────────────────────
#  TUNABLE DEFAULTS
# ─────────────────────────────────────────────────────────────────────────────
# LBPH confidence: LOWER = more confident / stricter match
# Values above this threshold are treated as "unknown"
LBPH_THRESHOLD           = 90.0     # 0–200 typical range; 90 is balanced

ALARM_COOLDOWN_SECONDS   = 10       # min seconds between repeated alarms
UNKNOWN_FRAME_THRESHOLD  = 5        # consecutive unknown frames before alarm
HAAR_SCALE               = 1.1      # detection scale factor
HAAR_NEIGHBORS           = 5        # min neighbours for valid detection

SUPPORTED_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".tiff")

# ─────────────────────────────────────────────────────────────────────────────
#  OpenCV COLORS (BGR)
# ─────────────────────────────────────────────────────────────────────────────
C_GREEN  = (0, 215, 0)
C_RED    = (0, 0, 215)
C_WHITE  = (255, 255, 255)
C_CYAN   = (255, 210, 0)
C_YELLOW = (0, 200, 255)

# ─────────────────────────────────────────────────────────────────────────────
#  TKINTER THEME
# ─────────────────────────────────────────────────────────────────────────────
TK_BG    = "#0d1117"
TK_CARD  = "#161b22"
TK_BORD  = "#30363d"
TK_GRN   = "#3fb950"
TK_RED   = "#f85149"
TK_YEL   = "#d29922"
TK_BLUE  = "#58a6ff"
TK_TEXT  = "#c9d1d9"
TK_MUTE  = "#8b949e"
TK_ACC   = "#1f6feb"


# ─────────────────────────────────────────────────────────────────────────────
#  SETUP HELPERS
# ─────────────────────────────────────────────────────────────────────────────
def ensure_dirs():
    for d in [AUTHORIZED_DIR, SCREENSHOTS_DIR, LOGS_DIR]:
        os.makedirs(d, exist_ok=True)
    if not os.path.exists(SECURITY_LOG_CSV):
        with open(SECURITY_LOG_CSV, "w", newline="") as f:
            csv.writer(f).writerow(["Date", "Time", "Person Status", "Image Path"])
    if not os.path.exists(ATTENDANCE_CSV):
        with open(ATTENDANCE_CSV, "w", newline="") as f:
            csv.writer(f).writerow(["Date", "Time", "Name", "ID", "Status"])


def load_config() -> dict:
    cfg = {
        "lbph_threshold"       : LBPH_THRESHOLD,
        "alarm_cooldown"       : ALARM_COOLDOWN_SECONDS,
        "unknown_threshold"    : UNKNOWN_FRAME_THRESHOLD,
        "camera_index"         : 0,
    }
    if os.path.exists(CONFIG_FILE):
        try:
            with open(CONFIG_FILE) as f:
                cfg.update(json.load(f))
        except Exception:
            pass
    return cfg


def save_config(cfg: dict):
    with open(CONFIG_FILE, "w") as f:
        json.dump(cfg, f, indent=2)


# ─────────────────────────────────────────────────────────────────────────────
#  FACE DATABASE + LBPH TRAINER
# ─────────────────────────────────────────────────────────────────────────────
class FaceDatabase:
    """
    Loads authorized face images, detects the face region with Haar cascade,
    and trains an LBPH recognizer.

    Label mapping:  integer label  →  {"name": ..., "id": ...}
    """

    def __init__(self, directory: str):
        self.directory  = directory
        self.labels     = {}        # int → {name, id}
        self.recognizer = None
        self.load_count = 0
        self.fail_count = 0

        # Shared face detector (reused from engine)
        cascade = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        self._cascade = cv2.CascadeClassifier(cascade)

    # ── Public API ────────────────────────────────────────────────────────────

    def load(self, progress_cb=None) -> int:
        """Scan authorized_faces/, extract faces, train LBPH."""
        self.labels.clear()
        self.load_count = self.fail_count = 0

        files = [f for f in os.listdir(self.directory)
                 if f.lower().endswith(SUPPORTED_EXT)]

        faces_data   = []   # list of (gray_face_ndarray, label_int)
        label_counter = 0

        for idx, filename in enumerate(files):
            if progress_cb:
                progress_cb(idx, len(files), filename)

            path = os.path.join(self.directory, filename)
            name, pid = self._parse_name(filename)

            img = cv2.imread(path)
            if img is None:
                self.fail_count += 1
                continue

            gray   = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            gray   = cv2.equalizeHist(gray)
            rects  = self._cascade.detectMultiScale(
                gray, scaleFactor=1.05, minNeighbors=3, minSize=(40, 40))

            if len(rects) == 0:
                # No face detected by cascade → use the full image resized
                # (works when image is already a tight face crop)
                face = cv2.resize(gray, (150, 150))
            else:
                x, y, w, h = rects[0]
                face = cv2.resize(gray[y:y+h, x:x+w], (150, 150))

            label_int = label_counter
            self.labels[label_int] = {"name": name, "id": pid}
            faces_data.append((face, label_int))
            label_counter += 1
            self.load_count += 1

        # Train LBPH recognizer
        if faces_data:
            self.recognizer = cv2.face.LBPHFaceRecognizer_create()
            imgs, lbls = zip(*faces_data)
            self.recognizer.train(list(imgs), np.array(lbls))
        else:
            self.recognizer = None

        return self.load_count

    def predict(self, gray_face: np.ndarray, threshold: float):
        """
        Predict identity from a grayscale face crop.
        Returns (name, person_id, confidence) or ("Unknown", "", 999).
        Lower confidence = better match (LBPH convention).
        """
        if self.recognizer is None or not self.labels:
            return "Unknown", "", 999.0

        face_resized = cv2.resize(gray_face, (150, 150))
        label, conf  = self.recognizer.predict(face_resized)

        if conf <= threshold:
            rec = self.labels.get(label, {})
            return rec.get("name", "Unknown"), rec.get("id", ""), round(conf, 1)
        return "Unknown", "", round(conf, 1)

    @staticmethod
    def _parse_name(filename: str):
        stem  = os.path.splitext(filename)[0]
        parts = stem.split("_")
        if len(parts) >= 2:
            return " ".join(parts[:-1]).title(), parts[-1]
        return stem.replace("-", " ").title(), "N/A"


# ─────────────────────────────────────────────────────────────────────────────
#  ALARM PLAYER
# ─────────────────────────────────────────────────────────────────────────────
class AlarmPlayer:
    def __init__(self, path: str):
        self.path    = path
        self._lock   = threading.Lock()
        self._active = False

    def play(self):
        with self._lock:
            if self._active:
                return
            self._active = True
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        try:
            if os.path.exists(self.path):
                if platform.system() == "Windows":
                    import winsound
                    winsound.PlaySound(self.path, winsound.SND_FILENAME)
                elif platform.system() == "Darwin":
                    subprocess.call(["afplay", self.path])
                else:
                    subprocess.call(["aplay", self.path])
            else:
                if platform.system() == "Windows":
                    import winsound
                    for _ in range(3):
                        winsound.Beep(1000, 350)
                        time.sleep(0.1)
                else:
                    print("\a\a\a", end="", flush=True)
        except Exception as e:
            print(f"[ALARM] {e}")
        finally:
            with self._lock:
                self._active = False


# ─────────────────────────────────────────────────────────────────────────────
#  EVENT LOGGER
# ─────────────────────────────────────────────────────────────────────────────
class EventLogger:
    def log_security(self, status: str, img_path: str = ""):
        now = datetime.now()
        try:
            with open(SECURITY_LOG_CSV, "a", newline="") as f:
                csv.writer(f).writerow([
                    now.strftime("%Y-%m-%d"),
                    now.strftime("%H:%M:%S"),
                    status, img_path])
        except Exception as e:
            print(f"[LOG] {e}")

    def log_attendance(self, name: str, pid: str):
        now = datetime.now()
        try:
            with open(ATTENDANCE_CSV, "a", newline="") as f:
                csv.writer(f).writerow([
                    now.strftime("%Y-%m-%d"),
                    now.strftime("%H:%M:%S"),
                    name, pid, "Present"])
        except Exception as e:
            print(f"[LOG] {e}")


# ─────────────────────────────────────────────────────────────────────────────
#  RECOGNITION ENGINE  (background daemon thread)
# ─────────────────────────────────────────────────────────────────────────────
class RecognitionEngine:
    """
    Captures frames from webcam, detects faces with Haar cascade,
    recognises them with LBPH, and calls gui_callback with annotated frames.
    """

    def __init__(self, config: dict, db: FaceDatabase, gui_cb):
        self.config   = config
        self.db       = db
        self.gui_cb   = gui_cb
        self.alarm    = AlarmPlayer(ALARM_FILE)
        self.logger   = EventLogger()

        # Haar cascade (frontal + profile for better coverage)
        cas_dir = cv2.data.haarcascades
        self._frontal = cv2.CascadeClassifier(
            cas_dir + "haarcascade_frontalface_default.xml")
        self._profile = cv2.CascadeClassifier(
            cas_dir + "haarcascade_profileface.xml")

        self.running  = False
        self._thread  = None
        self._cap     = None

        self._unk_counters : dict = {}   # loc_key -> consecutive frames
        self._alarm_ts     : dict = {}   # loc_key -> last alarm time
        self._attend_ts    : dict = {}   # name    -> last log time

        self._SKIP = 2          # process every Nth frame
        self._cache = []        # result cache between process frames

    # ── Public ────────────────────────────────────────────────────────────────

    def start(self):
        if self.running:
            return
        self.running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self):
        self.running = False
        if self._thread:
            self._thread.join(timeout=3)
        if self._cap and self._cap.isOpened():
            self._cap.release()

    # ── Capture loop ──────────────────────────────────────────────────────────

    def _loop(self):
        cam  = self.config.get("camera_index", 0)
        back = cv2.CAP_DSHOW if platform.system() == "Windows" else cv2.CAP_ANY
        self._cap = cv2.VideoCapture(cam, back)

        if not self._cap.isOpened():
            self.gui_cb(None, {"error": "Cannot open camera"})
            return

        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        self._cap.set(cv2.CAP_PROP_FPS, 30)

        frame_n = 0
        fps_t   = time.time()
        fps_cnt = 0
        fps_val = 0.0

        while self.running:
            ret, frame = self._cap.read()
            if not ret:
                time.sleep(0.01)
                continue

            frame_n += 1
            fps_cnt += 1

            now = time.time()
            if now - fps_t >= 1.0:
                fps_val = fps_cnt / (now - fps_t)
                fps_cnt = 0
                fps_t   = now

            if frame_n % self._SKIP == 0:
                self._cache = self._process(frame)

            annotated = self._draw(frame.copy(), self._cache, fps_val)
            stats = {
                "fps"        : round(fps_val, 1),
                "faces"      : len(self._cache),
                "authorized" : sum(1 for r in self._cache if r["known"]),
                "unknown"    : sum(1 for r in self._cache if not r["known"]),
            }
            self.gui_cb(annotated, stats)

        if self._cap:
            self._cap.release()

    # ── Per-frame processing ──────────────────────────────────────────────────

    def _detect(self, frame):
        """
        Run Haar cascade on a small version for speed, then scale coords back.
        Combines frontal and profile detections, removes overlapping boxes.
        """
        scale = 0.4
        small = cv2.resize(frame, (0, 0), fx=scale, fy=scale)
        gray  = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        gray  = cv2.equalizeHist(gray)
        inv   = int(1 / scale)

        frontal = self._frontal.detectMultiScale(
            gray, scaleFactor=HAAR_SCALE, minNeighbors=HAAR_NEIGHBORS,
            minSize=(50, 50))
        profile = self._profile.detectMultiScale(
            gray, scaleFactor=HAAR_SCALE, minNeighbors=HAAR_NEIGHBORS,
            minSize=(50, 50))

        boxes = []
        for det in [frontal, profile]:
            if len(det) > 0:
                for (x, y, w, h) in det:
                    boxes.append((x*inv, y*inv, w*inv, h*inv))

        return self._nms(boxes)

    @staticmethod
    def _nms(boxes, overlap=0.4):
        """Simple greedy non-maximum suppression to remove duplicate boxes."""
        if not boxes:
            return []
        boxes = sorted(boxes, key=lambda b: b[2]*b[3], reverse=True)
        kept  = []
        for b in boxes:
            x1, y1, w1, h1 = b
            merged = False
            for k in kept:
                x2, y2, w2, h2 = k
                ix = max(0, min(x1+w1, x2+w2) - max(x1, x2))
                iy = max(0, min(y1+h1, y2+h2) - max(y1, y2))
                iou = (ix*iy) / min(w1*h1, w2*h2) if min(w1*h1, w2*h2) > 0 else 0
                if iou > overlap:
                    merged = True
                    break
            if not merged:
                kept.append(b)
        return kept

    def _process(self, frame):
        """Detect → crop → recognize → trigger side-effects."""
        thr     = self.config.get("lbph_threshold", LBPH_THRESHOLD)
        cooldown = self.config.get("alarm_cooldown", ALARM_COOLDOWN_SECONDS)
        unk_thr = self.config.get("unknown_threshold", UNKNOWN_FRAME_THRESHOLD)

        boxes   = self._detect(frame)
        results = []
        H, W    = frame.shape[:2]

        for (x, y, w, h) in boxes:
            x1, y1 = max(0, x), max(0, y)
            x2, y2 = min(W, x+w), min(H, y+h)

            crop  = frame[y1:y2, x1:x2]
            if crop.size == 0:
                continue

            gray  = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
            gray  = cv2.equalizeHist(gray)

            name, pid, conf = self.db.predict(gray, thr)
            known = (name != "Unknown")

            # Confidence display: invert so higher % = better
            conf_pct = max(0, round(100 - (conf / thr) * 100, 1)) if known else 0

            results.append({
                "x": x1, "y": y1, "w": x2-x1, "h": y2-y1,
                "name": name, "id": pid,
                "conf": conf_pct, "raw_conf": conf,
                "known": known,
            })

            if known:
                self._do_attendance(name, pid)
            else:
                self._do_unknown(frame, x1, y1, cooldown, unk_thr)

        # Prune stale counters
        active = {f"{r['x']//40}_{r['y']//40}" for r in results if not r["known"]}
        for k in list(self._unk_counters):
            if k not in active:
                del self._unk_counters[k]

        return results

    def _do_attendance(self, name, pid):
        now = time.time()
        if now - self._attend_ts.get(name, 0) > 300:
            self.logger.log_attendance(name, pid)
            self._attend_ts[name] = now

    def _do_unknown(self, frame, x, y, cooldown, threshold):
        key = f"{x//40}_{y//40}"
        cnt = self._unk_counters.get(key, 0) + 1
        self._unk_counters[key] = cnt

        if cnt == threshold:
            now = time.time()
            if now - self._alarm_ts.get(key, 0) > cooldown:
                self._alarm_ts[key] = now
                ts  = datetime.now().strftime("%Y%m%d_%H%M%S")
                img = os.path.join(SCREENSHOTS_DIR, f"unauthorized_{ts}.jpg")
                cv2.imwrite(img, frame)
                self.logger.log_security("Unauthorized Person", img)
                self.alarm.play()

    # ── Frame annotation ──────────────────────────────────────────────────────

    def _draw(self, frame, results, fps) -> np.ndarray:
        H, W = frame.shape[:2]

        # Top bar
        ov = frame.copy()
        cv2.rectangle(ov, (0, 0), (W, 46), (6, 8, 16), -1)
        cv2.addWeighted(ov, 0.80, frame, 0.20, 0, frame)
        cv2.putText(frame, "INSTITUTE SECURITY SYSTEM",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.70, C_CYAN, 1, cv2.LINE_AA)
        cv2.putText(frame, datetime.now().strftime("%Y-%m-%d  %H:%M:%S"),
                    (W-262, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.52, C_WHITE, 1, cv2.LINE_AA)
        cv2.putText(frame, f"FPS: {fps:.1f}",
                    (W-390, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.52, C_GREEN, 1, cv2.LINE_AA)
        cv2.putText(frame, "LBPH",
                    (W-445, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.48, C_YELLOW, 1, cv2.LINE_AA)

        # Face boxes
        for r in results:
            x, y, w, h = r["x"], r["y"], r["w"], r["h"]
            rx, by     = x + w, y + h
            col        = C_GREEN if r["known"] else C_RED
            label      = (f"{r['name']} {r['conf']:.0f}%"
                          if r["known"] else "UNKNOWN")
            status     = ("Authorized Person Detected"
                          if r["known"] else "ALERT: Unauthorized Person Detected")

            # Corner brackets
            seg = 22
            for (px, py) in [(x, y), (rx, y), (rx, by), (x, by)]:
                dx = seg  if px == x  else -seg
                dy = seg  if py == y  else -seg
                cv2.line(frame, (px, py), (px+dx, py), col, 2)
                cv2.line(frame, (px, py), (px, py+dy), col, 2)
            cv2.rectangle(frame, (x, y), (rx, by), col, 1)

            # Name badge
            by_lbl = y - 10 if y > 60 else by + 30
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.60, 2)
            cv2.rectangle(frame, (x, by_lbl-th-8), (x+tw+10, by_lbl+4), col, -1)
            cv2.putText(frame, label, (x+5, by_lbl),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.60, C_WHITE, 2, cv2.LINE_AA)

            # Status strip
            sy = by + 22
            (sw2, sh), _ = cv2.getTextSize(status, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 1)
            cv2.rectangle(frame, (x, sy-sh-6), (x+sw2+10, sy+4), (18, 18, 28), -1)
            cv2.putText(frame, status, (x+5, sy),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.52, col, 1, cv2.LINE_AA)

        # Bottom bar
        auth = sum(1 for r in results if r["known"])
        unk  = len(results) - auth
        cv2.rectangle(frame, (0, H-30), (W, H), (6, 8, 16), -1)
        cv2.putText(frame,
                    f"  Faces: {len(results)}   Authorized: {auth}   Unknown: {unk}",
                    (10, H-8), cv2.FONT_HERSHEY_SIMPLEX, 0.52, C_WHITE, 1, cv2.LINE_AA)
        cv2.putText(frame, "Press 'Q' to quit",
                    (W-162, H-8), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    (90, 90, 90), 1, cv2.LINE_AA)
        return frame


# ─────────────────────────────────────────────────────────────────────────────
#  TKINTER GUI  (dark professional theme)
# ─────────────────────────────────────────────────────────────────────────────
class SecurityGUI:
    def __init__(self, root: tk.Tk):
        self.root     = root
        self._db      = None
        self._engine  = None
        self._config  = load_config()
        self._slot    = [None, {}]   # [frame, stats] — single-slot ring buffer
        self._running = False
        self._alerting = False

        self._setup_window()
        self._build_ui()
        self._refresh_loop()

    # ── Window ────────────────────────────────────────────────────────────────

    def _setup_window(self):
        self.root.title("Institute Face Recognition Security System")
        self.root.configure(bg=TK_BG)
        self.root.resizable(True, True)
        W, H = 1200, 760
        sw, sh = self.root.winfo_screenwidth(), self.root.winfo_screenheight()
        self.root.geometry(f"{W}x{H}+{(sw-W)//2}+{(sh-H)//2}")
        self.root.minsize(900, 580)

    # ── Build UI ──────────────────────────────────────────────────────────────

    def _build_ui(self):
        self._build_header()
        self._build_body()
        self._build_footer()

    def _build_header(self):
        hdr = tk.Frame(self.root, bg="#0a0e14", height=64)
        hdr.pack(fill="x")
        hdr.pack_propagate(False)

        lf = tk.Frame(hdr, bg="#0a0e14")
        lf.pack(side="left", padx=20, pady=10)
        tk.Label(lf, text="🛡", font=("Segoe UI Emoji", 24),
                 bg="#0a0e14", fg=TK_BLUE).pack(side="left", padx=(0, 10))
        tf = tk.Frame(lf, bg="#0a0e14")
        tf.pack(side="left")
        tk.Label(tf, text="INSTITUTE SECURITY SYSTEM",
                 font=("Consolas", 16, "bold"),
                 bg="#0a0e14", fg=TK_TEXT).pack(anchor="w")
        tk.Label(tf, text="Real-Time Face Recognition & Monitoring",
                 font=("Segoe UI", 9), bg="#0a0e14", fg=TK_MUTE).pack(anchor="w")

        rf = tk.Frame(hdr, bg="#0a0e14")
        rf.pack(side="right", padx=20)
        self._dot = tk.Label(rf, text="●", font=("Segoe UI", 14),
                             bg="#0a0e14", fg=TK_MUTE)
        self._dot.pack(side="left", padx=(0, 6))
        self._status_lbl = tk.Label(rf, text="OFFLINE",
                                    font=("Consolas", 11, "bold"),
                                    bg="#0a0e14", fg=TK_MUTE)
        self._status_lbl.pack(side="left")

    def _build_body(self):
        body = tk.Frame(self.root, bg=TK_BG)
        body.pack(fill="both", expand=True, padx=10, pady=(0, 4))

        # Video panel (left)
        left = tk.Frame(body, bg=TK_CARD,
                        highlightbackground=TK_BORD, highlightthickness=1)
        left.pack(side="left", fill="both", expand=True, padx=(0, 6))

        ch = tk.Frame(left, bg=TK_CARD)
        ch.pack(fill="x", padx=10, pady=(8, 4))
        tk.Label(ch, text="📹  Live Camera Feed",
                 font=("Segoe UI", 10, "bold"),
                 bg=TK_CARD, fg=TK_TEXT).pack(side="left")
        self._cam_lbl = tk.Label(ch, text="⏸ Stopped",
                                 font=("Segoe UI", 9), bg=TK_CARD, fg=TK_MUTE)
        self._cam_lbl.pack(side="right")
        tk.Frame(left, bg=TK_BORD, height=1).pack(fill="x")

        self._video = tk.Label(left, bg="#060a0f",
                               text="Camera feed will appear here\n\nClick  ▶ Start System  to begin",
                               font=("Segoe UI", 13), fg=TK_MUTE, compound="center")
        self._video.pack(fill="both", expand=True, padx=2, pady=2)

        # Side panel (right)
        right = tk.Frame(body, bg=TK_BG, width=310)
        right.pack(side="right", fill="y")
        right.pack_propagate(False)

        self._build_stats(right)
        self._build_controls(right)
        self._build_log(right)

    def _card(self, parent, title):
        f = tk.Frame(parent, bg=TK_CARD,
                     highlightbackground=TK_BORD, highlightthickness=1)
        tk.Label(f, text=title, font=("Segoe UI", 9, "bold"),
                 bg=TK_CARD, fg=TK_TEXT, padx=12, pady=8).pack(anchor="w")
        tk.Frame(f, bg=TK_BORD, height=1).pack(fill="x")
        return f

    def _build_stats(self, parent):
        card = self._card(parent, "📊  Live Statistics")
        card.pack(fill="x", pady=(0, 6))

        g = tk.Frame(card, bg=TK_CARD)
        g.pack(fill="x", padx=12, pady=(4, 8))
        g.columnconfigure(0, weight=1)
        g.columnconfigure(1, weight=1)

        self._slbls = {}
        for i, (title, key, color, val) in enumerate([
            ("FPS",        "fps",        TK_BLUE, "0.0"),
            ("Faces",      "faces",      TK_TEXT, "0"),
            ("Authorized", "authorized", TK_GRN,  "0"),
            ("Unknown",    "unknown",    TK_RED,  "0"),
        ]):
            r, c = divmod(i, 2)
            cell = tk.Frame(g, bg="#1c2128",
                            highlightbackground=TK_BORD, highlightthickness=1)
            cell.grid(row=r, column=c, padx=4, pady=4, sticky="nsew")
            tk.Label(cell, text=title, font=("Segoe UI", 8),
                     bg="#1c2128", fg=TK_MUTE).pack(pady=(6, 0))
            lbl = tk.Label(cell, text=val,
                           font=("Consolas", 22, "bold"),
                           bg="#1c2128", fg=color)
            lbl.pack(pady=(0, 6))
            self._slbls[key] = lbl

        self._alert_banner = tk.Label(card, text="",
                                      font=("Segoe UI", 9, "bold"),
                                      bg=TK_CARD, fg=TK_RED)
        self._alert_banner.pack(pady=(0, 4))

    def _build_controls(self, parent):
        card = self._card(parent, "⚙️  Controls")
        card.pack(fill="x", pady=(0, 6))

        bf = tk.Frame(card, bg=TK_CARD)
        bf.pack(fill="x", padx=12, pady=(4, 4))

        self._start_btn = tk.Button(bf, text="▶  Start System",
                                    font=("Segoe UI", 10, "bold"),
                                    bg=TK_GRN, fg="#0d1117",
                                    activebackground="#2ea043",
                                    relief="flat", pady=8, cursor="hand2",
                                    command=self._start)
        self._start_btn.pack(fill="x", pady=(0, 6))

        self._stop_btn = tk.Button(bf, text="⏹  Stop System",
                                   font=("Segoe UI", 10, "bold"),
                                   bg="#21262d", fg=TK_TEXT,
                                   activebackground="#30363d",
                                   relief="flat", pady=8, cursor="hand2",
                                   state="disabled", command=self._stop)
        self._stop_btn.pack(fill="x", pady=(0, 6))

        for (label, color, cmd) in [
            ("🔄  Reload Face Database",  TK_YEL,  self._reload),
            ("📂  Open Authorized Faces", TK_BLUE, lambda: self._open(AUTHORIZED_DIR)),
            ("📋  View Logs & Attendance", TK_BLUE, lambda: self._open(BASE_DIR)),
        ]:
            tk.Button(bf, text=label, font=("Segoe UI", 9),
                      bg="#21262d", fg=color, activebackground="#30363d",
                      relief="flat", pady=6, cursor="hand2",
                      command=cmd).pack(fill="x", pady=(0, 4))

        # LBPH threshold slider
        sf = tk.Frame(card, bg=TK_CARD)
        sf.pack(fill="x", padx=12, pady=(8, 12))
        tk.Label(sf, text="LBPH Threshold  (lower = stricter)",
                 font=("Segoe UI", 8), bg=TK_CARD, fg=TK_MUTE).pack(anchor="w")
        self._thr_var = tk.DoubleVar(
            value=self._config.get("lbph_threshold", LBPH_THRESHOLD))
        self._thr_lbl = tk.Label(sf, text=f"{self._thr_var.get():.0f}",
                                 font=("Consolas", 9), bg=TK_CARD, fg=TK_TEXT)
        self._thr_lbl.pack(anchor="e")
        ttk.Scale(sf, from_=40, to=150, variable=self._thr_var,
                  orient="horizontal", command=self._on_thr).pack(fill="x")
        tk.Label(sf, text="40 (strict)   ←———→   150 (lenient)",
                 font=("Segoe UI", 7), bg=TK_CARD, fg=TK_MUTE).pack(anchor="center")

    def _build_log(self, parent):
        card = self._card(parent, "📝  Security Log")
        card.pack(fill="both", expand=True)

        self._log = scrolledtext.ScrolledText(
            card, height=8, wrap="word",
            bg="#0d1117", fg=TK_TEXT,
            font=("Consolas", 8),
            insertbackground=TK_TEXT,
            relief="flat", bd=0, selectbackground=TK_ACC)
        self._log.pack(fill="both", expand=True, padx=8, pady=(0, 8))
        self._log.configure(state="disabled")
        self._log.tag_config("ok",    foreground=TK_GRN)
        self._log.tag_config("alert", foreground=TK_RED)
        self._log.tag_config("info",  foreground=TK_BLUE)
        self._log.tag_config("dim",   foreground=TK_MUTE)

        self._log_write("Engine: OpenCV LBPH Face Recognizer", "info")
        self._log_write("Add photos to authorized_faces/ then click Start.", "dim")

    def _build_footer(self):
        ft = tk.Frame(self.root, bg="#0a0e14", height=28)
        ft.pack(fill="x", side="bottom")
        ft.pack_propagate(False)
        tk.Label(ft,
                 text="Institute Face Recognition Security System  |  Press Q in video window to stop",
                 font=("Segoe UI", 8), bg="#0a0e14", fg=TK_MUTE
                 ).pack(side="left", padx=12, pady=6)
        self._db_lbl = tk.Label(ft, text="DB: Not loaded",
                                font=("Segoe UI", 8), bg="#0a0e14", fg=TK_MUTE)
        self._db_lbl.pack(side="right", padx=12)

    # ── Actions ───────────────────────────────────────────────────────────────

    def _load_db(self) -> int:
        self._log_write("Loading & training face database...", "info")
        self._db = FaceDatabase(AUTHORIZED_DIR)

        def prog(i, total, fn):
            self._log_write(f"  Processing: {fn}", "dim")

        count = self._db.load(prog)
        self._log_write(
            f"Done: {count} face(s) trained | {self._db.fail_count} skipped",
            "info" if count else "alert")
        self._db_lbl.configure(
            text=f"DB: {count} face(s)",
            fg=TK_GRN if count else TK_YEL)
        return count

    def _start(self):
        count = self._load_db()
        if count == 0:
            self._log_write(
                "WARNING: No faces in DB. Add images to authorized_faces/ and reload.",
                "alert")

        self._config["lbph_threshold"] = self._thr_var.get()
        save_config(self._config)

        self._engine = RecognitionEngine(self._config, self._db, self._on_frame)
        self._engine.start()
        self._running = True

        self._start_btn.configure(state="disabled")
        self._stop_btn.configure(state="normal")
        self._dot.configure(fg=TK_GRN)
        self._status_lbl.configure(text="MONITORING", fg=TK_GRN)
        self._cam_lbl.configure(text="🟢 Active")
        self._log_write("System started — monitoring active.", "ok")

    def _stop(self):
        if self._engine:
            self._engine.stop()
            self._engine = None
        self._running = False
        self._start_btn.configure(state="normal")
        self._stop_btn.configure(state="disabled")
        self._dot.configure(fg=TK_MUTE)
        self._status_lbl.configure(text="OFFLINE", fg=TK_MUTE)
        self._cam_lbl.configure(text="⏸ Stopped")
        self._video.configure(image="",
                              text="Camera stopped\n\nClick Start System to resume",
                              fg=TK_MUTE)
        self._log_write("System stopped.", "dim")

    def _reload(self):
        count = self._load_db()
        if self._engine:
            self._engine.db = self._db

    def _open(self, path):
        if platform.system() == "Windows":
            os.startfile(path)
        elif platform.system() == "Darwin":
            subprocess.call(["open", path])
        else:
            subprocess.call(["xdg-open", path])

    def _on_thr(self, val):
        v = round(float(val))
        self._thr_lbl.configure(text=str(v))
        self._config["lbph_threshold"] = v
        if self._engine:
            self._engine.config["lbph_threshold"] = v

    # ── Frame callback ────────────────────────────────────────────────────────

    def _on_frame(self, frame, stats):
        self._slot = [frame, stats]

    # ── UI refresh ~30fps ─────────────────────────────────────────────────────

    def _refresh_loop(self):
        try:
            frame, stats = self._slot
            if frame is not None:
                self._show(frame)
                self._update_stats(stats)
                self._slot = [None, {}]
        except Exception:
            pass
        self.root.after(33, self._refresh_loop)

    def _show(self, frame: np.ndarray):
        cw = self._video.winfo_width()
        ch = self._video.winfo_height()
        if cw < 10:
            cw, ch = 800, 540
        H, W  = frame.shape[:2]
        scale = min(cw/W, ch/H)
        nw, nh = int(W*scale), int(H*scale)
        rgb   = cv2.cvtColor(cv2.resize(frame, (nw, nh)), cv2.COLOR_BGR2RGB)
        imgtk = ImageTk.PhotoImage(Image.fromarray(rgb))
        self._video.configure(image=imgtk, text="")
        self._video._img = imgtk

    def _update_stats(self, stats):
        for key, lbl in self._slbls.items():
            v = stats.get(key, 0)
            lbl.configure(text=f"{v:.1f}" if key == "fps" else str(v))

        if stats.get("unknown", 0) > 0:
            if not self._alerting:
                self._alerting = True
                self._alert_banner.configure(text="⚠  UNAUTHORIZED PERSON DETECTED")
                self._log_write("ALERT: Unauthorized person in frame!", "alert")
        else:
            if self._alerting:
                self._alerting = False
                self._alert_banner.configure(text="")

    def _log_write(self, msg, tag="dim"):
        def _do():
            self._log.configure(state="normal")
            ts = datetime.now().strftime("%H:%M:%S")
            self._log.insert("end", f"[{ts}] {msg}\n", tag)
            self._log.see("end")
            self._log.configure(state="disabled")
        self.root.after(0, _do)

    # ── Cleanup ────────────────────────────────────────────────────────────────

    def on_closing(self):
        if self._running:
            self._stop()
        save_config(self._config)
        self.root.destroy()


# ─────────────────────────────────────────────────────────────────────────────
#  HEADLESS MODE
# ─────────────────────────────────────────────────────────────────────────────
def run_headless(config):
    db = FaceDatabase(AUTHORIZED_DIR)
    print(f"[INFO] Loading database...")
    n = db.load()
    print(f"[INFO] {n} faces loaded. Starting camera...")

    slot = [None]
    def cb(frame, stats):
        slot[0] = frame

    engine = RecognitionEngine(config, db, cb)
    engine.start()
    print("[INFO] Running. Press Q to quit.")
    while True:
        if slot[0] is not None:
            cv2.imshow("Institute Security System", slot[0])
        if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q")):
            break
    engine.stop()
    cv2.destroyAllWindows()


# ─────────────────────────────────────────────────────────────────────────────
#  ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────
def main():
    ensure_dirs()
    cfg = load_config()
    if "--headless" in sys.argv or "--no-gui" in sys.argv:
        run_headless(cfg)
    else:
        root = tk.Tk()
        app  = SecurityGUI(root)
        root.protocol("WM_DELETE_WINDOW", app.on_closing)
        try:
            root.mainloop()
        except KeyboardInterrupt:
            app.on_closing()


if __name__ == "__main__":
    main()
