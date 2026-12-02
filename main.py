"""God's Eye | Sentinel AI

Headless-first face-recognition surveillance server (Flask + Waitress) with an
optional pywebview desktop shell (`python main.py --desktop`).

Architecture (single file, by design for now):

    CameraWorker (1 thread / camera)   capture -> record -> publish MJPEG
            |  latest frame slot
    InferenceWorker (1 thread)         round-robin over cameras, ONE GPU session
            |  detections / events
    Gallery / EventStore               atomic-swap embedding matrix, cooldown log
    Flask routes                       read state only; never touch cameras/GPU directly
"""
from __future__ import annotations

import argparse
import atexit
import collections
import json
import logging
import os
import re
import shutil
import signal
import threading
import time
import urllib.parse
import urllib.request
import uuid
from datetime import datetime
from types import SimpleNamespace

import cv2
import numpy as np
from flask import Flask, Response, jsonify, render_template, request, send_from_directory
from werkzeug.utils import secure_filename

log = logging.getLogger("godseye")

# --------------------------------------------------------------------------- #
# Configuration (override with GODSEYE_<NAME> environment variables)
# --------------------------------------------------------------------------- #
BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def _env(name, default, cast=str):
    raw = os.environ.get(f"GODSEYE_{name}")
    if raw is None or raw.strip() == "":
        return default
    try:
        return cast(raw.strip())
    except ValueError:
        logging.getLogger("godseye").warning("Ignoring invalid GODSEYE_%s=%r", name, raw)
        return default


def _int_list(raw):
    return [int(x) for x in raw.split(",") if x.strip()]


CONFIG = SimpleNamespace(
    app_title="God's Eye | Sentinel AI",
    host=_env("HOST", "127.0.0.1"),
    port=_env("PORT", 5000, int),
    threads=_env("THREADS", 20, int),            # one thread per open MJPEG stream + API calls
    cameras=list(dict.fromkeys(_env("CAMERAS", [0, 1, 2], _int_list))),
    cam_backend=_env("CAM_BACKEND", "auto").lower(),   # auto | dshow | msmf
    cam_width=_env("CAM_WIDTH", 640, int),
    cam_height=_env("CAM_HEIGHT", 480, int),
    model=_env("MODEL", "buffalo_l"),
    det_size=_env("DET_SIZE", 640, int),
    threshold=_env("THRESHOLD", 0.45, float),    # cosine similarity for a match
    detect_fps=_env("DETECT_FPS", 5.0, float),   # max inferences / second / camera
    det_persist=_env("DET_PERSIST", 0.6, float), # seconds a box stays drawn between inferences
    cooldown=_env("COOLDOWN", 15.0, float),      # seconds between log entries per person+camera
    jpeg_quality=_env("JPEG_QUALITY", 80, int),
    segment_seconds=_env("SEGMENT_SECONDS", 600, int),
    max_recordings_gb=_env("MAX_RECORDINGS_GB", 20.0, float),
    max_snapshots=_env("MAX_SNAPSHOTS", 500, int),
    max_upload_mb=_env("MAX_UPLOAD_MB", 512, int),
)

TARGETS_DIR = os.path.join(BASE_DIR, "targets")
RECORDINGS_DIR = os.path.join(BASE_DIR, "recordings")
DETECTIONS_DIR = os.path.join(BASE_DIR, "detections")
UPLOADS_DIR = os.path.join(BASE_DIR, "uploads")
ANALYSIS_DIR = os.path.join(BASE_DIR, "analysis_results")
for _d in (TARGETS_DIR, RECORDINGS_DIR, DETECTIONS_DIR, UPLOADS_DIR, ANALYSIS_DIR):
    os.makedirs(_d, exist_ok=True)

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v", ".wmv"}
NAME_RE = re.compile(r"^\w[\w .\-]{0,63}$")
RECORDING_RE = re.compile(r"^[\w\-. ]+\.avi$")

SHUTDOWN = threading.Event()


# --------------------------------------------------------------------------- #
# Safety helpers
# --------------------------------------------------------------------------- #
def safe_join(base, *parts):
    """Join `parts` under `base`; raise ValueError if the result escapes `base`."""
    base_abs = os.path.abspath(base)
    path = os.path.abspath(os.path.join(base_abs, *parts))
    if path == base_abs or os.path.commonpath([base_abs, path]) != base_abs:
        raise ValueError("path escapes base directory")
    return path


def valid_name(raw):
    """Return a cleaned target name or None if it is not acceptable."""
    name = (raw or "").strip()
    if not NAME_RE.match(name) or name.endswith((".", " ")):
        return None
    return name


def ext_of(filename):
    return os.path.splitext(filename or "")[1].lower()


def err(msg, code=400):
    return jsonify(status="error", msg=msg), code


# --------------------------------------------------------------------------- #
# AI engine (single shared ONNX session, guarded by a lock)
# --------------------------------------------------------------------------- #
ENGINE = None
INFER_LOCK = threading.Lock()


def init_engine():
    global ENGINE
    import onnxruntime as ort
    from insightface.app import FaceAnalysis

    available = ort.get_available_providers()
    log.info("ONNX Runtime %s, available providers: %s", ort.__version__, available)
    has_cuda = "CUDAExecutionProvider" in available
    providers = (["CUDAExecutionProvider"] if has_cuda else []) + ["CPUExecutionProvider"]
    if not has_cuda:
        log.warning("=" * 70)
        log.warning("CUDAExecutionProvider is NOT available - running on CPU (slow).")
        log.warning("Typical cause: the CPU 'onnxruntime' wheel is installed next to")
        log.warning("'onnxruntime-gpu' and shadows it. Install ONLY onnxruntime-gpu.")
        log.warning("=" * 70)

    engine = FaceAnalysis(
        name=CONFIG.model,
        allowed_modules=["detection", "recognition"],   # skip landmark / gender-age nets
        providers=providers,
    )
    engine.prepare(ctx_id=0 if has_cuda else -1, det_size=(CONFIG.det_size, CONFIG.det_size))

    for task, model in engine.models.items():
        session = getattr(model, "session", None)
        if session is not None:
            active = session.get_providers()
            log.info("Model %-12s running on: %s", task, active)
            if has_cuda and active and active[0] != "CUDAExecutionProvider":
                log.warning("Model %s fell back to %s (check CUDA/cuDNN DLLs on PATH)", task, active[0])
    ENGINE = engine
    log.info("AI engine ready (%s).", "GPU/CUDA" if has_cuda else "CPU")


def detect(img):
    with INFER_LOCK:
        return ENGINE.get(img)


def largest_face(faces):
    return max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))


# --------------------------------------------------------------------------- #
# Gallery of known faces: pre-stacked matrix, atomic swap, on-disk embedding cache
# --------------------------------------------------------------------------- #
class Gallery:
    CACHE_FILE = os.path.join(TARGETS_DIR, ".embeddings.json")

    def __init__(self):
        self._state = (np.zeros((0, 512), np.float32), [])   # (matrix, names), swapped atomically
        self._people = []
        self._cache = {}
        self._reload_lock = threading.Lock()
        self._load_cache()

    def _load_cache(self):
        try:
            with open(self.CACHE_FILE, "r", encoding="utf-8") as fh:
                data = json.load(fh)
            if data.get("model") == CONFIG.model:
                self._cache = {k: tuple(v) for k, v in data.get("entries", {}).items()}
        except (OSError, ValueError):
            self._cache = {}

    def _save_cache(self):
        try:
            tmp = self.CACHE_FILE + ".tmp"
            with open(tmp, "w", encoding="utf-8") as fh:
                json.dump({"model": CONFIG.model, "entries": self._cache}, fh)
            os.replace(tmp, self.CACHE_FILE)
        except OSError:
            log.exception("Could not write embedding cache")

    def snapshot(self):
        return self._state

    def people(self):
        return list(self._people)

    def person_count(self):
        return len(set(self._state[1]))

    def reload(self):
        """Rescan targets/. Only new/changed images are run through the model."""
        with self._reload_lock:
            t0 = time.time()
            new_cache, embs, names, people = {}, [], [], []
            computed = 0
            for person in sorted(os.listdir(TARGETS_DIR)):
                pdir = os.path.join(TARGETS_DIR, person)
                if person.startswith(".") or not os.path.isdir(pdir):
                    continue
                files = sorted(f for f in os.listdir(pdir) if ext_of(f) in IMAGE_EXT)
                valid, thumb = 0, None
                for fname in files:
                    key = f"{person}/{fname}"
                    path = os.path.join(pdir, fname)
                    try:
                        st = os.stat(path)
                    except OSError:
                        continue
                    cached = self._cache.get(key)
                    if cached and cached[0] == st.st_mtime_ns and cached[1] == st.st_size:
                        emb = cached[2]
                    else:
                        emb = None
                        img = cv2.imread(path)
                        if img is not None:
                            faces = detect(img)
                            if faces:
                                emb = [float(x) for x in largest_face(faces).normed_embedding]
                        computed += 1
                    new_cache[key] = (st.st_mtime_ns, st.st_size, emb)
                    if emb is not None:
                        embs.append(emb)
                        names.append(person)
                        valid += 1
                        thumb = thumb or fname
                people.append({"name": person, "thumb": thumb or (files[0] if files else None),
                               "valid_images": valid, "total_images": len(files)})
            dim = len(embs[0]) if embs else 512
            matrix = np.asarray(embs, dtype=np.float32).reshape(-1, dim)
            changed = computed or set(new_cache) != set(self._cache)
            self._cache = new_cache
            self._state = (matrix, names)       # single reference assignment = atomic
            self._people = people
            if changed:
                self._save_cache()
            log.info("Gallery: %d embeddings / %d people (%d new, %.1fs)",
                     len(names), len(set(names)), computed, time.time() - t0)


GALLERY = Gallery()


# --------------------------------------------------------------------------- #
# Event log with per-(person, camera) cooldown
# --------------------------------------------------------------------------- #
HISTORY_PATH = os.path.join(DETECTIONS_DIR, "history.json")
HISTORY_MAX = 2000
SNAPSHOT_RE = re.compile(r"^(?P<name>.+)_(?P<ts>\d{9,11})_(?P<id>\d+)\.jpg$")


def _safe_name(name):
    return re.sub(r"[^\w\-]", "_", name)


class EventStore:
    """Cooldown-gated sighting log. Every sighting links its snapshot file and (if the
    camera was recording at that moment) the recording segment, and the full history is
    persisted to detections/history.json (atomic write) so it survives restarts."""

    def __init__(self):
        self._lock = threading.Lock()
        self._io_lock = threading.Lock()
        self._next_id = 1
        self._last = {}
        self._commits = 0
        self._dirty = False
        self._saved_at = 0.0
        self.log = []          # newest first, last 50
        self.timeline = {}     # name -> [{id,time,date,cam}]
        self.history = []      # newest first, last HISTORY_MAX full records
        self._load()

    # ---- persistence ------------------------------------------------------
    def _load(self):
        records = None
        try:
            with open(HISTORY_PATH, encoding="utf-8") as fh:
                data = json.load(fh)
            if isinstance(data, list):
                records = [r for r in data if isinstance(r, dict) and "id" in r and "name" in r]
        except FileNotFoundError:
            records = self._backfill()
            self._dirty = bool(records)
        except (OSError, ValueError):
            log.exception("Could not read %s; starting with empty history", HISTORY_PATH)
        if not records:
            return
        records.sort(key=lambda r: (r.get("ts") or 0, r["id"]), reverse=True)
        self.history = records[:HISTORY_MAX]
        self.log = self.history[:50]
        for rec in reversed(self.history):
            events = self.timeline.setdefault(rec["name"], [])
            events.append({"id": rec["id"], "time": rec.get("time", ""), "date": rec.get("date", ""),
                           "cam": rec.get("cam", "")})
            del events[:-200]
        self._next_id = max(int(r["id"]) for r in self.history) + 1
        log.info("Loaded %d sightings from history", len(self.history))

    @staticmethod
    def _backfill():
        """First run after upgrade: rebuild sightings from snapshot files already on disk."""
        try:
            names = {_safe_name(d): d for d in os.listdir(TARGETS_DIR)
                     if os.path.isdir(os.path.join(TARGETS_DIR, d))}
            files = os.listdir(DETECTIONS_DIR)
        except OSError:
            return []
        out = []
        for fname in files:
            m = SNAPSHOT_RE.match(fname)
            if not m:
                continue
            ts = int(m["ts"])
            when = datetime.fromtimestamp(ts)
            name = names.get(m["name"], m["name"])
            out.append({"id": int(m["id"]), "name": name, "cam": "Unknown", "cam_id": None, "score": None,
                        "time": when.strftime("%H:%M:%S"), "date": when.strftime("%Y-%m-%d"), "ts": ts,
                        "snapshot": f"/detections/{urllib.parse.quote(fname)}", "snapshot_file": fname,
                        "recording": None, "rec_offset": None, "legacy": True})
        return out

    def _write(self, data):
        tmp = HISTORY_PATH + ".tmp"
        with self._io_lock:
            try:
                with open(tmp, "w", encoding="utf-8") as fh:
                    json.dump(data, fh, ensure_ascii=False)
                    fh.flush()
                    os.fsync(fh.fileno())
                os.replace(tmp, HISTORY_PATH)       # atomic: readers never see a half-written file
            except OSError:
                log.exception("Could not save %s", HISTORY_PATH)

    def flush(self, force=False):
        """Write history if it changed; throttled to once per 2 s unless forced."""
        with self._lock:
            if not self._dirty or (not force and time.monotonic() - self._saved_at < 2.0):
                return
            data, self._dirty, self._saved_at = list(self.history), False, time.monotonic()
        self._write(data)

    # ---- sightings --------------------------------------------------------
    def reserve(self, name, cam_id, score):
        now = time.monotonic()
        with self._lock:
            key = (name, cam_id)
            if now - self._last.get(key, -1e9) < CONFIG.cooldown:
                return None
            self._last[key] = now
            eid = self._next_id
            self._next_id += 1
        when = datetime.now()
        return {"id": eid, "name": name, "cam": f"Cam {cam_id}", "cam_id": cam_id, "score": score,
                "time": when.strftime("%H:%M:%S"), "date": when.strftime("%Y-%m-%d"), "ts": int(when.timestamp()),
                "snapshot": None, "snapshot_file": None, "recording": None, "rec_offset": None}

    def commit(self, entry):
        with self._lock:
            self.log.insert(0, entry)
            del self.log[50:]
            events = self.timeline.setdefault(entry["name"], [])
            events.append({"id": entry["id"], "time": entry["time"], "date": entry["date"], "cam": entry["cam"]})
            del events[:-200]
            self.history.insert(0, entry)
            del self.history[HISTORY_MAX:]
            self._dirty = True
            self._commits += 1
            return self._commits

    def view(self):
        with self._lock:
            return list(self.log), {k: list(v) for k, v in self.timeline.items()}

    def history_view(self):
        with self._lock:
            return [dict(r) for r in self.history]


EVENTS = EventStore()


def prune_snapshots():
    limit = CONFIG.max_snapshots
    if limit <= 0:
        return
    try:
        files = [os.path.join(DETECTIONS_DIR, f) for f in os.listdir(DETECTIONS_DIR) if f.endswith(".jpg")]
        if len(files) <= limit:
            return
        files.sort(key=os.path.getmtime)
        for path in files[:len(files) - limit]:
            try:
                os.remove(path)
            except OSError:
                pass
    except OSError:
        log.exception("Snapshot pruning failed")


# --------------------------------------------------------------------------- #
# Drawing / placeholder frames
# --------------------------------------------------------------------------- #
def draw_detection(frame, det):
    x1, y1, x2, y2 = det["box"]
    if det["known"]:
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 3)
        cv2.putText(frame, f"{det['name']} ({det['score']}%)", (x1, max(15, y1 - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
    else:
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 1)


_PLACEHOLDERS = {}


def placeholder_jpeg(lines, color=(255, 255, 255)):
    key = (tuple(lines), color)
    cached = _PLACEHOLDERS.get(key)
    if cached is None:
        img = np.zeros((480, 640, 3), np.uint8)
        for i, text in enumerate(lines):
            scale, thick = (0.9, 2) if i == 0 else (0.5, 1)
            (w, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
            cv2.putText(img, text, ((640 - w) // 2, 220 + i * 40), cv2.FONT_HERSHEY_SIMPLEX,
                        scale, color if i == 0 else (130, 130, 130), thick)
        ok, buf = cv2.imencode(".jpg", img)
        cached = buf.tobytes() if ok else b""
        _PLACEHOLDERS[key] = cached
    return cached


# --------------------------------------------------------------------------- #
# Recorder (owned by a CameraWorker; always finalized by close())
# --------------------------------------------------------------------------- #
_PRUNE_LOCK = threading.Lock()
WORKERS = {}


def active_recordings():
    return {w.recorder.active_name for w in WORKERS.values()} - {None}


def prune_recordings():
    limit = CONFIG.max_recordings_gb * 1024 ** 3
    if limit <= 0:
        return
    with _PRUNE_LOCK:
        active = active_recordings()
        files, total = [], 0
        for fname in os.listdir(RECORDINGS_DIR):
            if not fname.lower().endswith(".avi"):
                continue
            path = os.path.join(RECORDINGS_DIR, fname)
            try:
                size, mtime = os.path.getsize(path), os.path.getmtime(path)
            except OSError:
                continue
            total += size
            if fname not in active:
                files.append((mtime, size, path))
        for _, size, path in sorted(files):
            if total <= limit:
                break
            try:
                os.remove(path)
                total -= size
                log.info("Retention: removed %s", os.path.basename(path))
            except OSError:
                pass


class Recorder:
    WARMUP_FRAMES = 25   # frames used to measure the camera's real FPS

    def __init__(self, cam_id):
        self.cam_id = cam_id
        self.writer = None
        self.path = None
        self.size = None
        self.fps = None
        self._warm, self._warm_t = [], []
        self._started = 0.0
        self._retry_at = 0.0

    @property
    def active_name(self):
        path = self.path
        return os.path.basename(path) if (self.writer is not None and path) else None

    def write(self, frame):
        h, w = frame.shape[:2]
        if self.writer is None:
            if time.monotonic() < self._retry_at:
                return
            if self.fps is None:
                self._warm.append(frame)
                self._warm_t.append(time.monotonic())
                if len(self._warm) < self.WARMUP_FRAMES:
                    return
                span = self._warm_t[-1] - self._warm_t[0]
                self.fps = min(60.0, max(5.0, round((len(self._warm) - 1) / span, 1))) if span > 0 else 20.0
                pending, self._warm, self._warm_t = self._warm, [], []
                if self._open(w, h):
                    for f in pending:
                        self._put(f)
                return
            if not self._open(w, h):
                return
        elif time.monotonic() - self._started > CONFIG.segment_seconds:
            self.close()
            return
        self._put(frame)

    def _put(self, frame):
        if frame.shape[1] != self.size[0] or frame.shape[0] != self.size[1]:
            frame = cv2.resize(frame, self.size)
        self.writer.write(frame)

    def _open(self, w, h):
        stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        path = os.path.join(RECORDINGS_DIR, f"Cam{self.cam_id}_{stamp}.avi")
        writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"XVID"), self.fps, (w, h))
        if not writer.isOpened():
            log.error("[Cam %s] Could not open recorder %s", self.cam_id, path)
            self._retry_at = time.monotonic() + 30
            return False
        self.size, self.path, self._started = (w, h), path, time.monotonic()
        self.writer = writer
        log.info("[Cam %s] Recording -> %s @ %.1f fps", self.cam_id, os.path.basename(path), self.fps)
        threading.Thread(target=prune_recordings, daemon=True).start()
        return True

    def elapsed(self):
        """Seconds since the current segment started (None when not recording)."""
        return round(time.monotonic() - self._started, 1) if self.writer is not None else None

    def close(self):
        writer, self.writer = self.writer, None
        self._warm, self._warm_t = [], []
        if writer is not None:
            try:
                writer.release()
                log.info("[Cam %s] Recording finalized: %s", self.cam_id,
                         os.path.basename(self.path or ""))
            except Exception:
                log.exception("[Cam %s] Recorder release failed", self.cam_id)


# --------------------------------------------------------------------------- #
# Camera worker: capture + record + publish, independent of any HTTP client
# --------------------------------------------------------------------------- #
class CameraWorker(threading.Thread):
    def __init__(self, cam_id):
        super().__init__(name=f"cam-{cam_id}", daemon=True)
        self.cam_id = cam_id
        self.stop_event = threading.Event()
        self.wake = threading.Event()
        self.paused = False
        self.state = "connecting"
        self.recorder = Recorder(cam_id)
        # published MJPEG frame
        self.cond = threading.Condition()
        self.jpeg = placeholder_jpeg(["STARTING...", f"CAM-{cam_id}"])
        self.seq = 0
        self.viewers = 0
        # latest raw frame + detections
        self._lock = threading.Lock()
        self._raw, self._raw_ts, self._raw_seq = None, 0.0, 0
        self._infer_seq, self._infer_ts = 0, 0.0
        self._dets, self._dets_ts = [], 0.0

    # ---- state / control -------------------------------------------------
    def set_paused(self, paused):
        self.paused = bool(paused)
        self.wake.set()

    def _set_state(self, state):
        if state != self.state:
            log.info("[Cam %s] %s -> %s", self.cam_id, self.state, state)
            self.state = state

    def info(self):
        return {"id": self.cam_id, "state": self.state, "paused": self.paused,
                "recording": self.recorder.active_name is not None, "viewers": self.viewers}

    # ---- viewers ---------------------------------------------------------
    def add_viewer(self):
        with self.cond:
            self.viewers += 1

    def remove_viewer(self):
        with self.cond:
            self.viewers = max(0, self.viewers - 1)

    def publish(self, jpeg):
        with self.cond:
            self.jpeg = jpeg
            self.seq += 1
            self.cond.notify_all()

    # ---- frame slots -----------------------------------------------------
    def latest_raw(self, max_age=2.0):
        with self._lock:
            if self._raw is not None and time.time() - self._raw_ts <= max_age:
                return self._raw.copy()
        return None

    def _clear_frames(self):
        with self._lock:
            self._raw, self._dets = None, []

    def take_for_inference(self, now):
        with self._lock:
            if (self.paused or self._raw is None or self._raw_seq == self._infer_seq
                    or now - self._infer_ts < 1.0 / max(CONFIG.detect_fps, 0.1)):
                return None
            self._infer_seq, self._infer_ts = self._raw_seq, now
            return self._raw

    def set_detections(self, dets):
        with self._lock:
            self._dets, self._dets_ts = dets, time.time()

    def _current_dets(self, now):
        with self._lock:
            return self._dets if now - self._dets_ts <= CONFIG.det_persist else []

    # ---- thread body -----------------------------------------------------
    def _open(self):
        backend = {"dshow": cv2.CAP_DSHOW, "msmf": cv2.CAP_MSMF}.get(CONFIG.cam_backend)
        cap = cv2.VideoCapture(self.cam_id, backend) if backend else cv2.VideoCapture(self.cam_id)
        if not cap.isOpened():
            cap.release()
            return None
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, CONFIG.cam_width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CONFIG.cam_height)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap

    def _show(self, lines, color):
        self.publish(placeholder_jpeg(lines, color))

    def run(self):
        cap, fails, backoff = None, 0, 1.0
        try:
            while not self.stop_event.is_set():
                if self.paused:
                    if cap is not None:
                        cap.release()
                        cap = None
                    self.recorder.close()
                    self._clear_frames()
                    self._set_state("paused")
                    self._show(["CAMERA PAUSED", f"CAM-{self.cam_id}", "Switch ON to resume"], (0, 165, 255))
                    self.wake.wait(0.5)
                    self.wake.clear()
                    continue

                if cap is None:
                    self._set_state("connecting")
                    log.info("[Cam %s] Connecting...", self.cam_id)
                    cap = self._open()
                    if cap is None:
                        self._show([f"SEARCHING CAM {self.cam_id}...", "Waiting for camera"], (255, 255, 255))
                        self.stop_event.wait(backoff)
                        backoff = min(backoff * 2, 10.0)
                        continue
                    backoff, fails = 1.0, 0

                ok, frame = cap.read()
                if not ok or frame is None:
                    fails += 1
                    if fails >= 5:
                        log.warning("[Cam %s] Signal lost. Reconnecting...", self.cam_id)
                        cap.release()
                        cap = None
                        self.recorder.close()
                        self._clear_frames()
                        self._set_state("error")
                        self._show(["SIGNAL LOST", f"CAM-{self.cam_id}", "Reconnecting..."], (0, 0, 255))
                        self.stop_event.wait(1.0)
                    else:
                        time.sleep(0.05)
                    continue
                fails = 0
                self._set_state("live")
                self._on_frame(frame)
        except Exception:
            log.exception("[Cam %s] Worker crashed", self.cam_id)
            self._set_state("error")
        finally:
            if cap is not None:
                cap.release()
            self.recorder.close()
            self._set_state("stopped")
            with self.cond:
                self.cond.notify_all()

    def _on_frame(self, frame):
        try:
            self.recorder.write(frame)          # raw frame, no overlay
        except Exception:
            log.exception("[Cam %s] Recorder write failed", self.cam_id)
            self.recorder.close()
        with self._lock:
            self._raw, self._raw_ts = frame, time.time()
            self._raw_seq += 1
        if self.viewers > 0:                    # only pay for encoding when someone watches
            dets = self._current_dets(time.time())
            shown = frame.copy() if dets else frame
            for det in dets:
                draw_detection(shown, det)
            ok, buf = cv2.imencode(".jpg", shown, [cv2.IMWRITE_JPEG_QUALITY, CONFIG.jpeg_quality])
            if ok:
                self.publish(buf.tobytes())


# --------------------------------------------------------------------------- #
# Inference worker: one thread, one GPU session, round-robin over cameras
# --------------------------------------------------------------------------- #
class InferenceWorker(threading.Thread):
    def __init__(self):
        super().__init__(name="inference", daemon=True)

    def run(self):
        while not SHUTDOWN.is_set():
            did_work = False
            for worker in list(WORKERS.values()):
                if SHUTDOWN.is_set():
                    break
                frame = worker.take_for_inference(time.monotonic())
                if frame is None:
                    continue
                did_work = True
                try:
                    self._process(worker, frame)
                except Exception:
                    log.exception("[Cam %s] Inference failed", worker.cam_id)
            EVENTS.flush()
            if not did_work:
                SHUTDOWN.wait(0.01)
        EVENTS.flush(force=True)

    def _process(self, worker, frame):
        faces = detect(frame)
        matrix, names = GALLERY.snapshot()
        dets = []
        for face in faces:
            name, score, known = "Unknown", 0, False
            if matrix.shape[0]:
                sims = matrix @ face.normed_embedding
                best = int(np.argmax(sims))
                if sims[best] > CONFIG.threshold:
                    name, score, known = names[best], int(sims[best] * 100), True
            dets.append({"box": [int(v) for v in face.bbox], "name": name, "score": score, "known": known})
        worker.set_detections(dets)
        for det in dets:
            if det["known"]:
                self._log_event(worker, frame, det)

    def _log_event(self, worker, frame, det):
        entry = EVENTS.reserve(det["name"], worker.cam_id, det["score"])
        if entry is None:
            return
        fname = f"{_safe_name(det['name'])}_{entry['ts']}_{entry['id']}.jpg"
        shot = frame.copy()
        draw_detection(shot, det)
        cv2.imwrite(os.path.join(DETECTIONS_DIR, fname), shot)
        entry["snapshot"] = f"/detections/{urllib.parse.quote(fname)}"
        entry["snapshot_file"] = fname
        # Link the footage: the recording segment this camera is writing right now (if any).
        rec = worker.recorder
        entry["recording"] = rec.active_name
        entry["rec_offset"] = rec.elapsed() if entry["recording"] else None
        if EVENTS.commit(entry) % 25 == 0:
            prune_snapshots()


# --------------------------------------------------------------------------- #
# Footage analyzer: background jobs (one at a time) with progress + cancel
# --------------------------------------------------------------------------- #
JOBS = collections.OrderedDict()
JOBS_LOCK = threading.Lock()
ANALYSIS_SLOT = threading.Semaphore(1)


def _job_view(job):
    return {k: job[k] for k in ("id", "status", "progress", "results", "error")}


def _run_analysis(job, path):
    got_slot = False
    try:
        while not got_slot:
            if job["cancel"] or SHUTDOWN.is_set():
                job["status"] = "cancelled"
                return
            got_slot = ANALYSIS_SLOT.acquire(timeout=0.5)
        job["status"] = "running"
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            job["status"], job["error"] = "error", "Could not open video"
            return
        fps = cap.get(cv2.CAP_PROP_FPS)
        fps = fps if fps and fps == fps and fps > 0 else 25.0
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        step = max(1, round(fps / 5))
        idx, seen = 0, set()
        try:
            while True:
                if job["cancel"] or SHUTDOWN.is_set():
                    job["status"] = "cancelled"
                    return
                if not cap.grab():
                    break
                idx += 1
                if total:
                    job["progress"] = min(99, int(idx * 100 / total))
                if idx % step:
                    continue
                ok, frame = cap.retrieve()
                if not ok:
                    continue
                matrix, names = GALLERY.snapshot()
                if matrix.shape[0]:
                    for face in detect(frame):
                        sims = matrix @ face.normed_embedding
                        best = int(np.argmax(sims))
                        name = names[best]
                        if sims[best] > CONFIG.threshold and name not in seen:
                            seen.add(name)
                            x1, y1, x2, y2 = (int(v) for v in face.bbox)
                            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 3)
                            safe = re.sub(r"[^\w\-]", "_", name)
                            snap = f"analysis_{safe}_{job['id'][:8]}.jpg"
                            cv2.imwrite(os.path.join(ANALYSIS_DIR, snap), frame)
                            job["results"].append({
                                "name": name,
                                "timestamp": time.strftime("%H:%M:%S", time.gmtime(idx / fps)),
                                "snapshot": f"/analysis_results/{urllib.parse.quote(snap)}"})
                time.sleep(0.002)        # let live inference interleave
        finally:
            cap.release()
        job["status"], job["progress"] = "done", 100
    except Exception as exc:
        log.exception("Analysis job %s failed", job["id"])
        job["status"], job["error"] = "error", str(exc)
    finally:
        if got_slot:
            ANALYSIS_SLOT.release()
        try:
            os.remove(path)
        except OSError:
            pass


# --------------------------------------------------------------------------- #
# Flask app
# --------------------------------------------------------------------------- #
server = Flask(__name__, static_folder=None, template_folder=os.path.join(BASE_DIR, "templates"))
server.config["MAX_CONTENT_LENGTH"] = CONFIG.max_upload_mb * 1024 * 1024


@server.before_request
def csrf_guard():
    # A cross-site page cannot add a custom header without a CORS preflight, which we never grant.
    if request.method in ("POST", "PUT", "PATCH", "DELETE") \
            and request.headers.get("X-Requested-With") != "GodsEye":
        return err("Missing X-Requested-With header", 403)


@server.errorhandler(413)
def too_large(_):
    return err(f"Upload too large (limit {CONFIG.max_upload_mb} MB)", 413)


@server.route("/")
def index():
    return render_template("index.html", cam_indices=CONFIG.cameras)


@server.route("/healthz")
def healthz():
    return jsonify(status="ok")


def mjpeg_stream(worker):
    worker.add_viewer()
    last = -1
    try:
        while not SHUTDOWN.is_set():
            with worker.cond:
                worker.cond.wait_for(lambda: worker.seq != last or SHUTDOWN.is_set(), timeout=2.0)
                if worker.seq == last or SHUTDOWN.is_set():
                    continue
                jpeg, last = worker.jpeg, worker.seq
            yield (b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                   + str(len(jpeg)).encode() + b"\r\n\r\n" + jpeg + b"\r\n")
    finally:
        worker.remove_viewer()


@server.route("/video_feed/<int:cam_id>")
def video_feed(cam_id):
    worker = WORKERS.get(cam_id)
    if worker is None:
        return err("Unknown camera", 404)
    resp = Response(mjpeg_stream(worker), mimetype="multipart/x-mixed-replace; boundary=frame")
    resp.headers["Cache-Control"] = "no-store"
    return resp


@server.route("/api/cameras")
def api_cameras():
    return jsonify([w.info() for w in WORKERS.values()])


@server.route("/api/cameras/<int:cam_id>/toggle", methods=["POST"])
def toggle_camera(cam_id):
    worker = WORKERS.get(cam_id)
    if worker is None:
        return err("Unknown camera", 404)
    body = request.get_json(silent=True) or {}
    paused = body["paused"] if isinstance(body.get("paused"), bool) else not worker.paused
    worker.set_paused(paused)
    log.info("[Cam %s] %s by user", cam_id, "paused" if paused else "resumed")
    return jsonify(status="success", **worker.info())


@server.route("/api/stats")
def get_stats():
    logs, timeline = EVENTS.view()
    return jsonify({
        "total_targets": GALLERY.person_count(),
        "found_targets": len(timeline),
        "active_cams": sum(1 for w in WORKERS.values() if w.state == "live"),
        "latest_log": logs[0] if logs else None,
        "logs": logs[:10],
        "cameras": [w.info() for w in WORKERS.values()],
    })


@server.route("/api/timeline")
def get_timeline():
    return jsonify(EVENTS.view()[1])


@server.route("/api/recordings")
def get_recordings():
    active = active_recordings()
    files = []
    for fname in os.listdir(RECORDINGS_DIR):
        if not fname.lower().endswith(".avi"):
            continue
        path = os.path.join(RECORDINGS_DIR, fname)
        try:
            size, mtime = os.path.getsize(path), os.path.getmtime(path)
        except OSError:
            continue
        files.append({"filename": fname, "size": f"{round(size / (1024 * 1024), 2)} MB",
                      "recording": fname in active, "mtime": mtime})
    files.sort(key=lambda f: f["mtime"], reverse=True)
    return jsonify(files)


@server.route("/api/targets")
def get_targets():
    out = []
    for p in GALLERY.people():
        thumb = (f"/target_image/{urllib.parse.quote(p['name'])}/{urllib.parse.quote(p['thumb'])}"
                 if p["thumb"] else None)
        out.append({"name": p["name"], "url": thumb, "valid_images": p["valid_images"],
                    "total_images": p["total_images"]})
    return jsonify(out)


@server.route("/target_image/<name>/<filename>")
def serve_target_image(name, filename):
    try:
        return send_from_directory(safe_join(TARGETS_DIR, name), filename)
    except ValueError:
        return err("Not found", 404)


@server.route("/detections/<path:filename>")
def serve_detection_image(filename):
    # Snapshots only: never expose history.json or other files that live in the same folder.
    if ext_of(filename) not in IMAGE_EXT:
        return err("Not found", 404)
    try:
        path = safe_join(DETECTIONS_DIR, filename)
    except ValueError:
        return err("Not found", 404)
    return send_from_directory(DETECTIONS_DIR, os.path.relpath(path, DETECTIONS_DIR))


@server.route("/analysis_results/<path:filename>")
def serve_analysis_image(filename):
    return send_from_directory(ANALYSIS_DIR, filename)


@server.route("/download_video/<path:filename>")
def download_video(filename):
    return send_from_directory(RECORDINGS_DIR, filename, as_attachment=True)


def _playback_stream(path, start):
    """MJPEG playback of a recorded .avi (browsers cannot play XVID natively)."""
    cap = cv2.VideoCapture(path)
    try:
        if not cap.isOpened():
            return
        fps = cap.get(cv2.CAP_PROP_FPS)
        fps = fps if 1.0 <= fps <= 120.0 else 20.0
        if start > 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(start * fps))
        due = time.monotonic()
        while not SHUTDOWN.is_set():
            ok, frame = cap.read()
            if not ok:
                break
            if frame.shape[1] > 960:
                scale = 960 / frame.shape[1]
                frame = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 82])
            if not ok:
                continue
            data = buf.tobytes()
            yield (b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                   + str(len(data)).encode() + b"\r\n\r\n" + data + b"\r\n")
            due += 1.0 / fps                       # pace to real time
            wait = due - time.monotonic()
            if wait > 0:
                time.sleep(wait)
            else:
                due = time.monotonic()             # fell behind (slow client): don't burst
    finally:
        cap.release()


@server.route("/stream_recording/<filename>")
def stream_recording(filename):
    if not RECORDING_RE.match(filename) or secure_filename(filename) != filename:
        return err("Invalid file name", 400)
    try:
        path = safe_join(RECORDINGS_DIR, filename)
    except ValueError:
        return err("Invalid file name", 400)
    if not os.path.isfile(path):
        return err("Recording not found (it may have been deleted)", 404)
    probe = cv2.VideoCapture(path)
    try:
        playable = probe.isOpened() and probe.get(cv2.CAP_PROP_FRAME_COUNT) != 0
    finally:
        probe.release()
    if not playable:
        msg = ("Segment is still being written; try again once it closes" if filename in active_recordings()
               else "Recording could not be opened")
        return err(msg, 409)
    start = min(max(request.args.get("start", default=0.0, type=float) or 0.0, 0.0), 86400.0)
    resp = Response(_playback_stream(path, start), mimetype="multipart/x-mixed-replace; boundary=frame")
    resp.headers["Cache-Control"] = "no-store"
    return resp


@server.route("/api/history")
def api_history():
    """Persisted sightings (newest first), each linked to its snapshot and recording segment."""
    query = (request.args.get("name") or "").strip().lower()
    limit = min(max(request.args.get("limit", default=HISTORY_MAX, type=int), 1), HISTORY_MAX)
    active = active_recordings()
    out = []
    for rec in EVENTS.history_view():
        if query and query not in rec["name"].lower():
            continue
        snap = rec.get("snapshot_file")
        has_snap = bool(snap) and os.path.isfile(os.path.join(DETECTIONS_DIR, snap))
        rec["snapshot"] = f"/detections/{urllib.parse.quote(snap)}" if has_snap else None
        name = rec.get("recording")
        rec["recording_exists"] = bool(name) and os.path.isfile(os.path.join(RECORDINGS_DIR, name))
        rec["recording_active"] = name in active
        out.append(rec)
        if len(out) >= limit:
            break
    return jsonify(out)


@server.route("/delete_video/<path:filename>", methods=["DELETE"])
def delete_video(filename):
    if not RECORDING_RE.match(filename):
        return err("Invalid file name", 400)
    try:
        path = safe_join(RECORDINGS_DIR, filename)
    except ValueError:
        return err("Invalid file name", 400)
    if filename in active_recordings():
        return err("File is currently being recorded", 409)
    if not os.path.isfile(path):
        return err("File not found", 404)
    try:
        os.remove(path)
    except PermissionError:
        return err("File is in use by another process", 409)
    except OSError as exc:
        return err(str(exc), 500)
    return jsonify(status="success")


@server.route("/add_target_upload", methods=["POST"])
def add_target_upload():
    name = valid_name(request.form.get("name"))
    file = request.files.get("file")
    if not name:
        return err("Invalid name (letters, digits, space, _ . - ; max 64)")
    if not file or ext_of(file.filename) not in IMAGE_EXT:
        return err("Please upload an image (jpg, png, bmp, webp)")
    data = file.read()
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return err("File is not a readable image")
    if not detect(img):
        return err("No face detected in that image", 422)
    folder = safe_join(TARGETS_DIR, name)
    os.makedirs(folder, exist_ok=True)
    with open(os.path.join(folder, f"{int(time.time())}_{uuid.uuid4().hex[:8]}{ext_of(file.filename)}"), "wb") as fh:
        fh.write(data)
    GALLERY.reload()
    return jsonify(status="success")


@server.route("/add_target_capture", methods=["POST"])
def add_target_capture():
    name = valid_name(request.form.get("name"))
    if not name:
        return err("Invalid name (letters, digits, space, _ . - ; max 64)")
    frame = None
    for worker in WORKERS.values():          # fresh frames from live cameras only
        frame = worker.latest_raw()
        if frame is not None:
            break
    if frame is None:
        return err("No live camera available (cameras paused or disconnected)", 503)
    faces = detect(frame)
    if not faces:
        return err("No face detected in the camera frame", 422)
    folder = safe_join(TARGETS_DIR, name)
    os.makedirs(folder, exist_ok=True)
    cv2.imwrite(os.path.join(folder, f"capture_{int(time.time())}.jpg"), frame)
    GALLERY.reload()
    return jsonify(status="success")


@server.route("/delete_target/<target_name>", methods=["DELETE"])
def delete_target(target_name):
    name = valid_name(target_name)
    if not name:
        return err("Invalid name")
    try:
        folder = safe_join(TARGETS_DIR, name)
    except ValueError:
        return err("Invalid name")
    if not os.path.isdir(folder):
        return err("Target not found", 404)
    try:
        shutil.rmtree(folder)
    except OSError as exc:
        return err(str(exc), 500)
    GALLERY.reload()
    return jsonify(status="success")


@server.route("/analyze_video", methods=["POST"])
def analyze_video():
    file = request.files.get("file")
    if not file or ext_of(file.filename) not in VIDEO_EXT:
        return err("Please upload a video file")
    job_id = uuid.uuid4().hex
    path = os.path.join(UPLOADS_DIR, f"{job_id}{ext_of(file.filename)}")
    file.save(path)
    job = {"id": job_id, "status": "queued", "progress": 0, "results": [], "error": None, "cancel": False}
    with JOBS_LOCK:
        JOBS[job_id] = job
        while len(JOBS) > 20:
            JOBS.popitem(last=False)
    threading.Thread(target=_run_analysis, args=(job, path), name=f"analysis-{job_id[:6]}", daemon=True).start()
    return jsonify(status="accepted", job_id=job_id), 202


@server.route("/api/analysis/<job_id>")
def analysis_status(job_id):
    job = JOBS.get(job_id)
    if job is None:
        return err("Unknown job", 404)
    return jsonify(_job_view(job))


@server.route("/api/analysis/<job_id>/cancel", methods=["POST"])
def analysis_cancel(job_id):
    job = JOBS.get(job_id)
    if job is None:
        return err("Unknown job", 404)
    job["cancel"] = True
    return jsonify(status="success")


# --------------------------------------------------------------------------- #
# Lifecycle
# --------------------------------------------------------------------------- #
_INFERENCE = None
_shutdown_lock = threading.Lock()
_shutdown_done = False


def shutdown(*_):
    """Stop and join every worker so recordings are finalized. Idempotent."""
    global _shutdown_done
    with _shutdown_lock:
        if _shutdown_done:
            return
        _shutdown_done = True
    log.info("Shutting down: stopping camera workers...")
    SHUTDOWN.set()
    for worker in WORKERS.values():
        worker.stop_event.set()
        worker.wake.set()
        with worker.cond:
            worker.cond.notify_all()
    if _INFERENCE is not None and _INFERENCE.is_alive():
        _INFERENCE.join(timeout=10)
    for worker in WORKERS.values():
        if worker.is_alive():
            worker.join(timeout=10)
    EVENTS.flush(force=True)
    log.info("Shutdown complete; all recordings finalized.")


def _signal_handler(signum, _frame):
    shutdown()
    raise KeyboardInterrupt


def install_shutdown_hooks():
    atexit.register(shutdown)
    for name in ("SIGINT", "SIGTERM", "SIGBREAK"):
        sig = getattr(signal, name, None)
        if sig is not None:
            try:
                signal.signal(sig, _signal_handler)
            except ValueError:      # not in main thread
                pass


def bootstrap():
    global _INFERENCE
    print("------------------------------------------------")
    print(" SYSTEM STARTUP: Loading AI Models...")
    print("------------------------------------------------")
    init_engine()
    GALLERY.reload()
    for cam_id in CONFIG.cameras:
        WORKERS[cam_id] = CameraWorker(cam_id)
    _INFERENCE = InferenceWorker()
    _INFERENCE.start()
    for worker in WORKERS.values():
        worker.start()
    install_shutdown_hooks()


def run_desktop(host, port):
    import webview
    from waitress import create_server

    srv = create_server(server, host=host, port=port, threads=CONFIG.threads)
    threading.Thread(target=srv.run, name="waitress", daemon=True).start()
    url = f"http://{host}:{port}"
    for _ in range(60):                       # wait for readiness instead of sleeping blindly
        try:
            urllib.request.urlopen(f"{url}/healthz", timeout=1).read()
            break
        except OSError:
            time.sleep(0.5)
    webview.create_window(CONFIG.app_title, url, width=1280, height=850, background_color="#0b1121")
    webview.start()
    shutdown()
    srv.close()


def main():
    parser = argparse.ArgumentParser(description=CONFIG.app_title)
    parser.add_argument("--desktop", action="store_true", help="open in a native pywebview window")
    parser.add_argument("--host", default=CONFIG.host)
    parser.add_argument("--port", type=int, default=CONFIG.port)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
                        datefmt="%H:%M:%S")
    bootstrap()
    if args.desktop:
        run_desktop(args.host, args.port)
        return
    from waitress import serve
    log.info("Serving on http://%s:%s (threads=%d). Ctrl+C to stop.", args.host, args.port, CONFIG.threads)
    try:
        serve(server, host=args.host, port=args.port, threads=CONFIG.threads)
    finally:
        shutdown()


if __name__ == "__main__":
    main()
