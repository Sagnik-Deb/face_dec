"""Writes main.py — run once: py build_main.py"""
import os

SRC = r'''import cv2
import numpy as np
import os, csv, sys, time, threading, json
import tkinter as tk
from tkinter import ttk, scrolledtext
from datetime import datetime
from PIL import Image, ImageTk
import subprocess, platform
from collections import deque, Counter

# ── Paths ──────────────────────────────────────────────────────────────────
BASE_DIR         = os.path.dirname(os.path.abspath(__file__))
AUTHORIZED_DIR   = os.path.join(BASE_DIR, "authorized_faces")
SCREENSHOTS_DIR  = os.path.join(BASE_DIR, "screenshots")
LOGS_DIR         = os.path.join(BASE_DIR, "logs")
ALARM_FILE       = os.path.join(BASE_DIR, "alarm.wav")
ATTENDANCE_CSV   = os.path.join(BASE_DIR, "attendance.csv")
SECURITY_LOG_CSV = os.path.join(LOGS_DIR, "security_log.csv")
CONFIG_FILE      = os.path.join(BASE_DIR, "config.json")

# ── Defaults ───────────────────────────────────────────────────────────────
# LOWER threshold = stricter = fewer false matches.
# 85 rejects strangers; if YOU appear as Unknown raise to ~100
LBPH_THRESHOLD          = 220.0
VOTE_WINDOW             = 8      # frames of history per face location
VOTE_RATIO              = 0.60   # 60% of frames must agree -> Authorized
ALARM_COOLDOWN_SECONDS  = 10
UNKNOWN_FRAME_THRESHOLD = 8
SUPPORTED_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".tiff")

# ── OpenCV Colors (BGR) ────────────────────────────────────────────────────
C_GREEN  = (0, 215, 0)
C_RED    = (0, 0, 215)
C_WHITE  = (255, 255, 255)
C_CYAN   = (255, 210, 0)
C_YELLOW = (0, 200, 255)

# ── Tkinter Theme ──────────────────────────────────────────────────────────
TK_BG   = "#0d1117"
TK_CARD = "#161b22"
TK_BORD = "#30363d"
TK_GRN  = "#3fb950"
TK_RED  = "#f85149"
TK_YEL  = "#d29922"
TK_BLUE = "#58a6ff"
TK_TEXT = "#c9d1d9"
TK_MUTE = "#8b949e"
TK_ACC  = "#1f6feb"


# ── Setup ──────────────────────────────────────────────────────────────────
def ensure_dirs():
    for d in [AUTHORIZED_DIR, SCREENSHOTS_DIR, LOGS_DIR]:
        os.makedirs(d, exist_ok=True)
    if not os.path.exists(SECURITY_LOG_CSV):
        with open(SECURITY_LOG_CSV, "w", newline="") as f:
            csv.writer(f).writerow(["Date","Time","Person Status","Image Path"])
    if not os.path.exists(ATTENDANCE_CSV):
        with open(ATTENDANCE_CSV, "w", newline="") as f:
            csv.writer(f).writerow(["Date","Time","Name","ID","Status"])

def load_config():
    cfg = {"lbph_threshold": LBPH_THRESHOLD,
           "alarm_cooldown": ALARM_COOLDOWN_SECONDS,
           "unknown_threshold": UNKNOWN_FRAME_THRESHOLD,
           "camera_index": 0}
    if os.path.exists(CONFIG_FILE):
        try:
            with open(CONFIG_FILE, encoding="utf-8") as f:
                cfg.update(json.load(f))
        except Exception:
            pass
    return cfg

def save_config(cfg):
    with open(CONFIG_FILE, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)


# ── Face Database ──────────────────────────────────────────────────────────
class FaceDatabase:
    """
    Loads each authorized photo, extracts the face crop, generates ~25
    augmented variants (brightness, contrast, flip, gamma, blur, shifts),
    then trains an LBPH recognizer on all variants for webcam robustness.
    """
    def __init__(self, directory):
        self.directory  = directory
        self.labels     = {}
        self.recognizer = None
        self.load_count = 0
        self.fail_count = 0
        cas = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        self._cascade = cv2.CascadeClassifier(cas)

    def load(self, progress_cb=None):
        self.labels.clear()
        self.load_count = self.fail_count = 0
        files = [f for f in os.listdir(self.directory)
                 if f.lower().endswith(SUPPORTED_EXT)]
        faces_data, label_counter = [], 0

        for idx, filename in enumerate(files):
            if progress_cb:
                progress_cb(idx, len(files), filename)
            path = os.path.join(self.directory, filename)
            name, pid = self._parse(filename)
            img = cv2.imread(path)
            if img is None:
                self.fail_count += 1
                continue

            gray  = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            gray  = cv2.equalizeHist(gray)
            rects = self._cascade.detectMultiScale(
                gray, scaleFactor=1.05, minNeighbors=3, minSize=(40,40))
            if len(rects) > 0:
                x,y,w,h = rects[0]
                face = cv2.resize(gray[y:y+h, x:x+w], (150,150))
            else:
                face = cv2.resize(gray, (150,150))

            lbl = label_counter
            self.labels[lbl] = {"name": name, "id": pid}
            for v in self._augment(face):
                faces_data.append((v, lbl))
            label_counter  += 1
            self.load_count += 1
            print(f"[DB] Trained: {name} ({len(self._augment(face))} variants)", flush=True)

        if faces_data:
            self.recognizer = cv2.face.LBPHFaceRecognizer_create(
                radius=2, neighbors=16, grid_x=8, grid_y=8)
            imgs, lbls = zip(*faces_data)
            self.recognizer.train(list(imgs), np.array(lbls))
        else:
            self.recognizer = None
        return self.load_count

    def predict(self, gray_face, threshold):
        if self.recognizer is None or not self.labels:
            return "Unknown", "", 999.0
        face_r = cv2.resize(gray_face, (150,150))
        label, conf = self.recognizer.predict(face_r)
        if conf <= threshold:
            rec = self.labels.get(label, {})
            return rec.get("name","Unknown"), rec.get("id",""), round(conf,1)
        return "Unknown", "", round(conf,1)

    @staticmethod
    def _parse(filename):
        stem  = os.path.splitext(filename)[0]
        parts = stem.split("_")
        if len(parts) >= 2:
            return " ".join(parts[:-1]).title(), parts[-1]
        return stem.replace("-"," ").title(), "N/A"

    @staticmethod
    def _augment(face):
        variants = [face, cv2.flip(face, 1)]
        for delta in [-40,-20,+20,+40]:
            s = np.clip(face.astype(np.int16)+delta, 0, 255).astype(np.uint8)
            variants += [s, cv2.flip(s,1)]
        for alpha in [0.75, 0.85, 1.15, 1.25]:
            variants.append(np.clip(face.astype(np.float32)*alpha,0,255).astype(np.uint8))
        for gamma in [0.6, 0.8, 1.3, 1.6]:
            lut = np.array([min(255,int((i/255.0)**(1.0/gamma)*255)) for i in range(256)],dtype=np.uint8)
            variants.append(cv2.LUT(face, lut))
        variants += [cv2.GaussianBlur(face,(3,3),0), cv2.GaussianBlur(face,(5,5),0)]
        h, w = face.shape
        for dy,dx in [(-8,0),(8,0),(0,-8),(0,8),(-5,-5),(5,5)]:
            M = np.float32([[1,0,dx],[0,1,dy]])
            variants.append(cv2.warpAffine(face,M,(w,h),borderMode=cv2.BORDER_REPLICATE))
        return variants


# ── Temporal Voter ─────────────────────────────────────────────────────────
class TemporalVoter:
    """
    Keeps a sliding window of recent raw predictions per face location.
    Returns Authorized only when >=60% of recent frames agree on the name.
    This eliminates flicker and prevents strangers from slipping through.
    """
    def __init__(self, window=VOTE_WINDOW, ratio=VOTE_RATIO):
        self.window  = window
        self.ratio   = ratio
        self._hist   = {}

    def vote(self, loc_key, raw_name):
        hist = self._hist.setdefault(loc_key, deque(maxlen=self.window))
        hist.append(raw_name)
        counts = Counter(hist)
        top_name, top_count = counts.most_common(1)[0]
        if top_count / len(hist) >= self.ratio and top_name != "Unknown":
            return top_name
        return "Unknown"

    def purge(self, active_keys):
        for k in list(self._hist):
            if k not in active_keys:
                del self._hist[k]

    def reset(self):
        self._hist.clear()


# ── Alarm ──────────────────────────────────────────────────────────────────
class AlarmPlayer:
    def __init__(self, path):
        self.path    = path
        self._lock   = threading.Lock()
        self._active = False

    def play(self):
        with self._lock:
            if self._active: return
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
            elif platform.system() == "Windows":
                import winsound
                for _ in range(3): winsound.Beep(1000,350); time.sleep(0.1)
            else:
                print("\a\a\a", end="", flush=True)
        except Exception as e:
            print(f"[ALARM] {e}")
        finally:
            with self._lock: self._active = False


# ── Logger ─────────────────────────────────────────────────────────────────
class EventLogger:
    def log_security(self, status, img_path=""):
        now = datetime.now()
        try:
            with open(SECURITY_LOG_CSV,"a",newline="") as f:
                csv.writer(f).writerow([now.strftime("%Y-%m-%d"),
                                        now.strftime("%H:%M:%S"),status,img_path])
        except Exception as e: print(f"[LOG] {e}")

    def log_attendance(self, name, pid):
        now = datetime.now()
        try:
            with open(ATTENDANCE_CSV,"a",newline="") as f:
                csv.writer(f).writerow([now.strftime("%Y-%m-%d"),
                                        now.strftime("%H:%M:%S"),name,pid,"Present"])
        except Exception as e: print(f"[LOG] {e}")


# ── Recognition Engine ─────────────────────────────────────────────────────
class RecognitionEngine:
    def __init__(self, config, db, gui_cb):
        self.config   = config
        self.db       = db
        self.gui_cb   = gui_cb
        self.alarm    = AlarmPlayer(ALARM_FILE)
        self.logger   = EventLogger()
        self.voter    = TemporalVoter()
        cas           = cv2.data.haarcascades
        self._frontal = cv2.CascadeClassifier(cas+"haarcascade_frontalface_default.xml")
        self._profile = cv2.CascadeClassifier(cas+"haarcascade_profileface.xml")
        self.running  = False
        self._thread  = None
        self._cap     = None
        self._unk_cnt = {}
        self._alarm_ts= {}
        self._atnd_ts = {}
        self._SKIP    = 2
        self._cache   = []

    def start(self):
        if self.running: return
        self.running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self):
        self.running = False
        if self._thread: self._thread.join(timeout=3)
        if self._cap and self._cap.isOpened(): self._cap.release()

    def _loop(self):
        cam = self.config.get("camera_index", 0)
        self._cap = None
        for backend in ([cv2.CAP_DSHOW, cv2.CAP_ANY]
                        if platform.system()=="Windows" else [cv2.CAP_ANY]):
            cap = cv2.VideoCapture(cam, backend)
            if cap.isOpened():
                self._cap = cap
                print(f"[INFO] Camera opened (backend={backend})", flush=True)
                break
            cap.release()
        if self._cap is None:
            self.gui_cb(None, {"error":"Cannot open camera"}); return

        self._cap.set(cv2.CAP_PROP_FPS, 30)
        w = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        print(f"[INFO] Resolution: {w}x{h}", flush=True)

        # Warm-up
        print("[INFO] Camera warming up...", flush=True)
        for _ in range(60): self._cap.read()
        time.sleep(1.0)
        for _ in range(90):
            ret, t = self._cap.read()
            if ret and t is not None and t.mean() > 3.0:
                print(f"[INFO] Camera ready (brightness={t.mean():.1f})", flush=True)
                break
            time.sleep(0.05)
        else:
            print("[WARN] Camera still dark!", flush=True)

        frame_n=0; fps_t=time.time(); fps_cnt=0; fps_val=0.0

        while self.running:
            ret, frame = self._cap.read()
            if not ret: time.sleep(0.01); continue
            frame_n += 1; fps_cnt += 1
            now = time.time()
            if now-fps_t >= 1.0:
                fps_val=fps_cnt/(now-fps_t); fps_cnt=0; fps_t=now
            if frame_n % self._SKIP == 0:
                self._cache = self._process(frame)
            annotated = self._draw(frame.copy(), self._cache, fps_val)
            stats = {"fps":round(fps_val,1),"faces":len(self._cache),
                     "authorized":sum(1 for r in self._cache if r["known"]),
                     "unknown":sum(1 for r in self._cache if not r["known"])}
            self.gui_cb(annotated, stats)
        if self._cap: self._cap.release()

    def _detect(self, frame):
        scale=0.5
        small=cv2.resize(frame,(0,0),fx=scale,fy=scale)
        gray=cv2.cvtColor(small,cv2.COLOR_BGR2GRAY)
        gray=cv2.equalizeHist(gray)
        inv=1.0/scale
        frontal=self._frontal.detectMultiScale(gray,1.1,4,minSize=(30,30))
        profile=self._profile.detectMultiScale(gray,1.1,4,minSize=(30,30))
        boxes=[]
        for det in [frontal,profile]:
            if len(det)>0:
                for (x,y,w,h) in det:
                    boxes.append((int(x*inv),int(y*inv),int(w*inv),int(h*inv)))
        return self._nms(boxes)

    @staticmethod
    def _nms(boxes, overlap=0.4):
        if not boxes: return []
        boxes=sorted(boxes,key=lambda b:b[2]*b[3],reverse=True)
        kept=[]
        for b in boxes:
            x1,y1,w1,h1=b; merged=False
            for k in kept:
                x2,y2,w2,h2=k
                ix=max(0,min(x1+w1,x2+w2)-max(x1,x2))
                iy=max(0,min(y1+h1,y2+h2)-max(y1,y2))
                iou=(ix*iy)/min(w1*h1,w2*h2) if min(w1*h1,w2*h2)>0 else 0
                if iou>overlap: merged=True; break
            if not merged: kept.append(b)
        return kept

    def _process(self, frame):
        thr      = self.config.get("lbph_threshold", LBPH_THRESHOLD)
        cooldown = self.config.get("alarm_cooldown", ALARM_COOLDOWN_SECONDS)
        unk_thr  = self.config.get("unknown_threshold", UNKNOWN_FRAME_THRESHOLD)
        boxes    = self._detect(frame)
        results  = []
        H,W      = frame.shape[:2]
        active   = set()

        for (x,y,w,h) in boxes:
            x1,y1=max(0,x),max(0,y)
            x2,y2=min(W,x+w),min(H,y+h)
            crop=frame[y1:y2,x1:x2]
            if crop.size==0: continue
            gray=cv2.cvtColor(crop,cv2.COLOR_BGR2GRAY)
            gray=cv2.equalizeHist(gray)
            raw,pid,conf=self.db.predict(gray,thr)
            print(f"[DBG] conf={conf:.1f} raw={raw} thr={thr}", flush=True)

            loc=f"{x1//50}_{y1//50}"
            active.add(loc)
            stable=self.voter.vote(loc,raw)
            known=(stable!="Unknown")
            conf_pct=max(0,round(100-(conf/thr)*100,1)) if known else 0

            results.append({"x":x1,"y":y1,"w":x2-x1,"h":y2-y1,
                            "name":stable,"id":pid,"conf":conf_pct,"known":known})
            if known: self._attend(stable,pid)
            else:     self._unknown(frame,loc,cooldown,unk_thr)

        self.voter.purge(active)
        for k in list(self._unk_cnt):
            if k not in active: del self._unk_cnt[k]
        return results

    def _attend(self,name,pid):
        now=time.time()
        if now-self._atnd_ts.get(name,0)>300:
            self.logger.log_attendance(name,pid)
            self._atnd_ts[name]=now

    def _unknown(self,frame,loc,cooldown,threshold):
        cnt=self._unk_cnt.get(loc,0)+1
        self._unk_cnt[loc]=cnt
        if cnt==threshold:
            now=time.time()
            if now-self._alarm_ts.get(loc,0)>cooldown:
                self._alarm_ts[loc]=now
                ts=datetime.now().strftime("%Y%m%d_%H%M%S")
                img=os.path.join(SCREENSHOTS_DIR,f"unauthorized_{ts}.jpg")
                cv2.imwrite(img,frame)
                self.logger.log_security("Unauthorized Person",img)
                self.alarm.play()

    def _draw(self, frame, results, fps):
        H,W=frame.shape[:2]
        ov=frame.copy()
        cv2.rectangle(ov,(0,0),(W,46),(6,8,16),-1)
        cv2.addWeighted(ov,0.80,frame,0.20,0,frame)
        cv2.putText(frame,"INSTITUTE SECURITY SYSTEM",(10,30),
                    cv2.FONT_HERSHEY_SIMPLEX,0.70,C_CYAN,1,cv2.LINE_AA)
        cv2.putText(frame,datetime.now().strftime("%Y-%m-%d  %H:%M:%S"),
                    (W-262,30),cv2.FONT_HERSHEY_SIMPLEX,0.52,C_WHITE,1,cv2.LINE_AA)
        cv2.putText(frame,f"FPS:{fps:.1f}",(W-390,30),
                    cv2.FONT_HERSHEY_SIMPLEX,0.52,C_GREEN,1,cv2.LINE_AA)
        cv2.putText(frame,"LBPH+Vote",(W-470,30),
                    cv2.FONT_HERSHEY_SIMPLEX,0.46,C_YELLOW,1,cv2.LINE_AA)

        for r in results:
            x,y,w,h=r["x"],r["y"],r["w"],r["h"]
            rx,by=x+w,y+h
            col=C_GREEN if r["known"] else C_RED
            label=(f"{r['name']} {r['conf']:.0f}%" if r["known"] else "UNKNOWN")
            status=("Authorized Person Detected" if r["known"]
                    else "ALERT: Unauthorized Person Detected")
            seg=22
            for (px,py) in [(x,y),(rx,y),(rx,by),(x,by)]:
                dx=seg if px==x else -seg
                dy=seg if py==y else -seg
                cv2.line(frame,(px,py),(px+dx,py),col,2)
                cv2.line(frame,(px,py),(px,py+dy),col,2)
            cv2.rectangle(frame,(x,y),(rx,by),col,1)
            byl=y-10 if y>60 else by+30
            (tw,th),_=cv2.getTextSize(label,cv2.FONT_HERSHEY_SIMPLEX,0.60,2)
            cv2.rectangle(frame,(x,byl-th-8),(x+tw+10,byl+4),col,-1)
            cv2.putText(frame,label,(x+5,byl),
                        cv2.FONT_HERSHEY_SIMPLEX,0.60,C_WHITE,2,cv2.LINE_AA)
            sy=by+22
            (sw2,sh),_=cv2.getTextSize(status,cv2.FONT_HERSHEY_SIMPLEX,0.52,1)
            cv2.rectangle(frame,(x,sy-sh-6),(x+sw2+10,sy+4),(18,18,28),-1)
            cv2.putText(frame,status,(x+5,sy),
                        cv2.FONT_HERSHEY_SIMPLEX,0.52,col,1,cv2.LINE_AA)

        auth=sum(1 for r in results if r["known"])
        unk=len(results)-auth
        cv2.rectangle(frame,(0,H-30),(W,H),(6,8,16),-1)
        cv2.putText(frame,f"  Faces:{len(results)}  Authorized:{auth}  Unknown:{unk}",
                    (10,H-8),cv2.FONT_HERSHEY_SIMPLEX,0.52,C_WHITE,1,cv2.LINE_AA)
        cv2.putText(frame,"Press Q to quit",(W-160,H-8),
                    cv2.FONT_HERSHEY_SIMPLEX,0.45,(90,90,90),1,cv2.LINE_AA)
        return frame


# ── GUI ────────────────────────────────────────────────────────────────────
class SecurityGUI:
    def __init__(self, root):
        self.root      = root
        self._db       = None
        self._engine   = None
        self._config   = load_config()
        self._slot     = [None, {}]
        self._running  = False
        self._alerting = False
        self._setup_window()
        self._build_ui()
        self._refresh_loop()

    def _setup_window(self):
        self.root.title("Institute Face Recognition Security System")
        self.root.configure(bg=TK_BG)
        self.root.resizable(True, True)
        W,H=1200,760
        sw,sh=self.root.winfo_screenwidth(),self.root.winfo_screenheight()
        self.root.geometry(f"{W}x{H}+{(sw-W)//2}+{(sh-H)//2}")
        self.root.minsize(900,580)

    def _build_ui(self):
        self._build_header()
        self._build_body()
        self._build_footer()

    def _build_header(self):
        hdr=tk.Frame(self.root,bg="#0a0e14",height=64)
        hdr.pack(fill="x"); hdr.pack_propagate(False)
        lf=tk.Frame(hdr,bg="#0a0e14"); lf.pack(side="left",padx=20,pady=10)
        tk.Label(lf,text="[S]",font=("Consolas",20,"bold"),
                 bg="#0a0e14",fg=TK_BLUE).pack(side="left",padx=(0,10))
        tf=tk.Frame(lf,bg="#0a0e14"); tf.pack(side="left")
        tk.Label(tf,text="INSTITUTE SECURITY SYSTEM",
                 font=("Consolas",16,"bold"),bg="#0a0e14",fg=TK_TEXT).pack(anchor="w")
        tk.Label(tf,text="Real-Time Face Recognition & Monitoring",
                 font=("Segoe UI",9),bg="#0a0e14",fg=TK_MUTE).pack(anchor="w")
        rf=tk.Frame(hdr,bg="#0a0e14"); rf.pack(side="right",padx=20)
        self._dot=tk.Label(rf,text="*",font=("Consolas",18,"bold"),
                           bg="#0a0e14",fg=TK_MUTE)
        self._dot.pack(side="left",padx=(0,6))
        self._status_lbl=tk.Label(rf,text="OFFLINE",font=("Consolas",11,"bold"),
                                  bg="#0a0e14",fg=TK_MUTE)
        self._status_lbl.pack(side="left")

    def _build_body(self):
        body=tk.Frame(self.root,bg=TK_BG)
        body.pack(fill="both",expand=True,padx=10,pady=(0,4))
        left=tk.Frame(body,bg=TK_CARD,
                      highlightbackground=TK_BORD,highlightthickness=1)
        left.pack(side="left",fill="both",expand=True,padx=(0,6))
        ch=tk.Frame(left,bg=TK_CARD); ch.pack(fill="x",padx=10,pady=(8,4))
        tk.Label(ch,text="[CAM] Live Camera Feed",
                 font=("Segoe UI",10,"bold"),bg=TK_CARD,fg=TK_TEXT).pack(side="left")
        self._cam_lbl=tk.Label(ch,text="Stopped",
                               font=("Segoe UI",9),bg=TK_CARD,fg=TK_MUTE)
        self._cam_lbl.pack(side="right")
        tk.Frame(left,bg=TK_BORD,height=1).pack(fill="x")
        self._video=tk.Label(left,bg="#060a0f",
                             text="Camera feed will appear here\n\nClick Start System to begin",
                             font=("Segoe UI",13),fg=TK_MUTE,compound="center")
        self._video.pack(fill="both",expand=True,padx=2,pady=2)
        right=tk.Frame(body,bg=TK_BG,width=310)
        right.pack(side="right",fill="y"); right.pack_propagate(False)
        self._build_stats(right)
        self._build_controls(right)
        self._build_log(right)

    def _card(self,parent,title):
        f=tk.Frame(parent,bg=TK_CARD,highlightbackground=TK_BORD,highlightthickness=1)
        tk.Label(f,text=title,font=("Segoe UI",9,"bold"),
                 bg=TK_CARD,fg=TK_TEXT,padx=12,pady=8).pack(anchor="w")
        tk.Frame(f,bg=TK_BORD,height=1).pack(fill="x")
        return f

    def _build_stats(self,parent):
        card=self._card(parent,"[STATS] Live Statistics")
        card.pack(fill="x",pady=(0,6))
        g=tk.Frame(card,bg=TK_CARD); g.pack(fill="x",padx=12,pady=(4,8))
        g.columnconfigure(0,weight=1); g.columnconfigure(1,weight=1)
        self._slbls={}
        for i,(title,key,color,val) in enumerate([
            ("FPS","fps",TK_BLUE,"0.0"),("Faces","faces",TK_TEXT,"0"),
            ("Authorized","authorized",TK_GRN,"0"),("Unknown","unknown",TK_RED,"0")]):
            r,c=divmod(i,2)
            cell=tk.Frame(g,bg="#1c2128",highlightbackground=TK_BORD,highlightthickness=1)
            cell.grid(row=r,column=c,padx=4,pady=4,sticky="nsew")
            tk.Label(cell,text=title,font=("Segoe UI",8),
                     bg="#1c2128",fg=TK_MUTE).pack(pady=(6,0))
            lbl=tk.Label(cell,text=val,font=("Consolas",22,"bold"),
                         bg="#1c2128",fg=color); lbl.pack(pady=(0,6))
            self._slbls[key]=lbl
        self._alert_banner=tk.Label(card,text="",font=("Segoe UI",9,"bold"),
                                    bg=TK_CARD,fg=TK_RED)
        self._alert_banner.pack(pady=(0,4))

    def _build_controls(self,parent):
        card=self._card(parent,"[CTRL] Controls")
        card.pack(fill="x",pady=(0,6))
        bf=tk.Frame(card,bg=TK_CARD); bf.pack(fill="x",padx=12,pady=(4,4))
        self._start_btn=tk.Button(bf,text="Start System",
                                  font=("Segoe UI",10,"bold"),
                                  bg=TK_GRN,fg="#0d1117",activebackground="#2ea043",
                                  relief="flat",pady=8,cursor="hand2",command=self._start)
        self._start_btn.pack(fill="x",pady=(0,6))
        self._stop_btn=tk.Button(bf,text="Stop System",
                                 font=("Segoe UI",10,"bold"),
                                 bg="#21262d",fg=TK_TEXT,activebackground="#30363d",
                                 relief="flat",pady=8,cursor="hand2",
                                 state="disabled",command=self._stop)
        self._stop_btn.pack(fill="x",pady=(0,6))
        for (label,color,cmd) in [
            ("Reload Face Database",TK_YEL,self._reload),
            ("Open Authorized Faces",TK_BLUE,lambda:self._open(AUTHORIZED_DIR)),
            ("View Logs & Attendance",TK_BLUE,lambda:self._open(BASE_DIR))]:
            tk.Button(bf,text=label,font=("Segoe UI",9),bg="#21262d",fg=color,
                      activebackground="#30363d",relief="flat",pady=6,cursor="hand2",
                      command=cmd).pack(fill="x",pady=(0,4))
        sf=tk.Frame(card,bg=TK_CARD); sf.pack(fill="x",padx=12,pady=(8,12))
        tk.Label(sf,text="LBPH Threshold  (lower = stricter = fewer false matches)",
                 font=("Segoe UI",8),bg=TK_CARD,fg=TK_MUTE,
                 wraplength=260,justify="left").pack(anchor="w")
        self._thr_var=tk.DoubleVar(value=self._config.get("lbph_threshold",LBPH_THRESHOLD))
        self._thr_lbl=tk.Label(sf,text=f"{self._thr_var.get():.0f}",
                               font=("Consolas",11,"bold"),bg=TK_CARD,fg=TK_YEL)
        self._thr_lbl.pack(anchor="e")
        ttk.Scale(sf,from_=40,to=150,variable=self._thr_var,
                  orient="horizontal",command=self._on_thr).pack(fill="x")
        tk.Label(sf,text="40=strict (rejects strangers)   150=lenient (never miss you)",
                 font=("Segoe UI",7),bg=TK_CARD,fg=TK_MUTE,
                 wraplength=260,justify="center").pack(anchor="center")

    def _build_log(self,parent):
        card=self._card(parent,"[LOG] Security Log")
        card.pack(fill="both",expand=True)
        self._log=scrolledtext.ScrolledText(card,height=8,wrap="word",
                                            bg="#0d1117",fg=TK_TEXT,font=("Consolas",8),
                                            insertbackground=TK_TEXT,relief="flat",bd=0,
                                            selectbackground=TK_ACC)
        self._log.pack(fill="both",expand=True,padx=8,pady=(0,8))
        self._log.configure(state="disabled")
        self._log.tag_config("ok",    foreground=TK_GRN)
        self._log.tag_config("alert", foreground=TK_RED)
        self._log.tag_config("info",  foreground=TK_BLUE)
        self._log.tag_config("dim",   foreground=TK_MUTE)
        self._log_write("Engine: LBPH + Temporal Voting  v4.0","info")
        self._log_write("Threshold=85 (strict). Raise if YOU show as Unknown.","dim")

    def _build_footer(self):
        ft=tk.Frame(self.root,bg="#0a0e14",height=28)
        ft.pack(fill="x",side="bottom"); ft.pack_propagate(False)
        tk.Label(ft,text="Institute Face Recognition Security System  |  Press Q to stop",
                 font=("Segoe UI",8),bg="#0a0e14",fg=TK_MUTE).pack(side="left",padx=12,pady=6)
        self._db_lbl=tk.Label(ft,text="DB: Not loaded",
                              font=("Segoe UI",8),bg="#0a0e14",fg=TK_MUTE)
        self._db_lbl.pack(side="right",padx=12)

    # Actions
    def _load_db(self):
        self._log_write("Loading & training face database...","info")
        self._db=FaceDatabase(AUTHORIZED_DIR)
        def prog(i,total,fn): self._log_write(f"  Processing: {fn}","dim")
        count=self._db.load(prog)
        self._log_write(f"Done: {count} face(s) | {self._db.fail_count} skipped",
                        "info" if count else "alert")
        self._db_lbl.configure(text=f"DB: {count} face(s)",
                               fg=TK_GRN if count else TK_YEL)
        return count

    def _start(self):
        count=self._load_db()
        if count==0:
            self._log_write("WARNING: No faces loaded! Add photos to authorized_faces/","alert")
        self._config["lbph_threshold"]=self._thr_var.get()
        save_config(self._config)
        self._engine=RecognitionEngine(self._config,self._db,self._on_frame)
        self._engine.start(); self._running=True
        self._start_btn.configure(state="disabled")
        self._stop_btn.configure(state="normal")
        self._dot.configure(fg=TK_GRN)
        self._status_lbl.configure(text="MONITORING",fg=TK_GRN)
        self._cam_lbl.configure(text="Active")
        self._log_write("System started. Camera warming up (5-10 sec)...","ok")

    def _stop(self):
        if self._engine: self._engine.stop(); self._engine=None
        self._running=False
        self._start_btn.configure(state="normal")
        self._stop_btn.configure(state="disabled")
        self._dot.configure(fg=TK_MUTE)
        self._status_lbl.configure(text="OFFLINE",fg=TK_MUTE)
        self._cam_lbl.configure(text="Stopped")
        self._video.configure(image="",
                              text="Camera stopped\n\nClick Start System to resume",
                              fg=TK_MUTE)
        self._log_write("System stopped.","dim")

    def _reload(self):
        self._load_db()
        if self._engine:
            self._engine.db=self._db
            self._engine.voter=TemporalVoter()

    def _open(self,path):
        if platform.system()=="Windows": os.startfile(path)
        elif platform.system()=="Darwin": subprocess.call(["open",path])
        else: subprocess.call(["xdg-open",path])

    def _on_thr(self,val):
        v=round(float(val))
        self._thr_lbl.configure(text=str(v))
        self._config["lbph_threshold"]=v
        if self._engine:
            self._engine.config["lbph_threshold"]=v
            self._engine.voter=TemporalVoter()

    def _on_frame(self,frame,stats):
        self._slot=[frame,stats]

    def _refresh_loop(self):
        try:
            frame,stats=self._slot
            if frame is not None:
                self._show(frame); self._update_stats(stats)
                self._slot=[None,{}]
        except Exception: pass
        self.root.after(33,self._refresh_loop)

    def _show(self,frame):
        cw=self._video.winfo_width(); ch=self._video.winfo_height()
        if cw<10: cw,ch=800,540
        H,W=frame.shape[:2]; scale=min(cw/W,ch/H)
        nw,nh=int(W*scale),int(H*scale)
        rgb=cv2.cvtColor(cv2.resize(frame,(nw,nh)),cv2.COLOR_BGR2RGB)
        imgtk=ImageTk.PhotoImage(Image.fromarray(rgb))
        self._video.configure(image=imgtk,text="")
        self._video._img=imgtk

    def _update_stats(self,stats):
        for key,lbl in self._slbls.items():
            v=stats.get(key,0)
            lbl.configure(text=f"{v:.1f}" if key=="fps" else str(v))
        if stats.get("unknown",0)>0:
            if not self._alerting:
                self._alerting=True
                self._alert_banner.configure(text="!! UNAUTHORIZED PERSON DETECTED !!")
                self._log_write("ALERT: Unauthorized person in frame!","alert")
        else:
            if self._alerting:
                self._alerting=False; self._alert_banner.configure(text="")

    def _log_write(self,msg,tag="dim"):
        def _do():
            self._log.configure(state="normal")
            ts=datetime.now().strftime("%H:%M:%S")
            self._log.insert("end",f"[{ts}] {msg}\n",tag)
            self._log.see("end"); self._log.configure(state="disabled")
        self.root.after(0,_do)

    def on_closing(self):
        if self._running: self._stop()
        save_config(self._config); self.root.destroy()


# ── Headless mode ──────────────────────────────────────────────────────────
def run_headless(config):
    db=FaceDatabase(AUTHORIZED_DIR); db.load()
    slot=[None]
    def cb(frame,stats): slot[0]=frame
    engine=RecognitionEngine(config,db,cb); engine.start()
    print("[INFO] Running headless. Press Q to quit.")
    while True:
        if slot[0] is not None: cv2.imshow("Institute Security System",slot[0])
        if cv2.waitKey(1)&0xFF in (ord("q"),ord("Q")): break
    engine.stop(); cv2.destroyAllWindows()


# ── Entry point ────────────────────────────────────────────────────────────
def main():
    ensure_dirs(); cfg=load_config()
    if "--headless" in sys.argv or "--no-gui" in sys.argv:
        run_headless(cfg)
    else:
        root=tk.Tk(); app=SecurityGUI(root)
        root.protocol("WM_DELETE_WINDOW",app.on_closing)
        try: root.mainloop()
        except KeyboardInterrupt: app.on_closing()

if __name__=="__main__":
    main()
'''

dest = os.path.join(os.path.dirname(os.path.abspath(__file__)), "main.py")
with open(dest, "w", encoding="utf-8") as f:
    f.write(SRC)
print(f"main.py written ({len(SRC)} bytes)")
