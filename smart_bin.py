import time
import threading
import statistics
import base64
import numpy as np
import cv2
import RPi.GPIO as GPIO
from ultralytics import YOLO
from picamera2 import Picamera2
import firebase_admin
from firebase_admin import credentials, db
 
MODEL_PATH = "best.pt"
CONF_THRES = 0.55
IMGSZ = 640
 
RIGHT_TRIG, RIGHT_ECHO = 22, 23
LEFT_TRIG, LEFT_ECHO = 27, 17
 
SERVO_PIN = 4
SERVO_HZ = 50
SERVO_CENTER = 90
SERVO_LEFT = 30
SERVO_RIGHT = 150
SERVO_HOLD_SEC = 0.7
 
ULTRA_INTERVAL_SEC = 5.0
ULTRA_SAMPLES = 5
ULTRA_GAP_SEC = 0.04
ULTRA_TIMEOUT_SEC = 0.03
 
RIGHT_BIN_MIN_DIST_CM = 5.0
RIGHT_BIN_MAX_DIST_CM = 20.0
LEFT_BIN_MIN_DIST_CM = 5.0
LEFT_BIN_MAX_DIST_CM = 20.0
 
CAPTURE_FRAMES = 4
CAPTURE_GAP_SEC = 0.18
STABLE_MIN_VOTES = 2
FALLBACK_TO_BEST_CONF = True
 
CLASS_MAP = {
    "plastic": "right",
    "metal": "right",
    "glass": "right",
    "paper": "left",
    "cardboard": "left",
    "biodegradable": "center",
}
 
 
IMAGE_SEND_ENABLED = True
IMAGE_JPEG_QUALITY = 45
IMAGE_MAX_DIM = (320, 240)
 
FIREBASE_CRED_JSON = "./ServiceAcc.json"
FIREBASE_DB_URL = "https://trash-ca9b5-default-rtdb.europe-west1.firebasedatabase.app"
 
FB_CMD_CAPTURE = "commands/capture"
FB_CMD_STOPALL = "commands/stopAll"
 
GPIO.setmode(GPIO.BCM)
GPIO.setwarnings(False)
 
for pin in [RIGHT_TRIG, LEFT_TRIG]:
    GPIO.setup(pin, GPIO.OUT)
    GPIO.output(pin, 0)
 
for pin in [RIGHT_ECHO, LEFT_ECHO]:
    GPIO.setup(pin, GPIO.IN)
 
GPIO.setup(SERVO_PIN, GPIO.OUT)
servo = GPIO.PWM(SERVO_PIN, SERVO_HZ)
servo.start(0)
 
 
def norm_label(s):
    if s is None:
        return None
    return str(s).strip().lower()
    
def set_servo_angle(angle):
    angle = max(0, min(180, angle))
    duty = 2.0 + (angle / 18.0)
    servo.ChangeDutyCycle(duty)
    time.sleep(0.25)
    servo.ChangeDutyCycle(0)
 
def servo_act(direction):
    if direction == "left":
        set_servo_angle(SERVO_LEFT)
        time.sleep(SERVO_HOLD_SEC)
        set_servo_angle(SERVO_CENTER)
    elif direction == "right":
        set_servo_angle(SERVO_RIGHT)
        time.sleep(SERVO_HOLD_SEC)
        set_servo_angle(SERVO_CENTER)
    else:
        set_servo_angle(SERVO_CENTER)
 
def read_distance_cm(trig, echo):
    GPIO.output(trig, 0)
    time.sleep(0.0002)
 
    GPIO.output(trig, 1)
    time.sleep(0.00001)
    GPIO.output(trig, 0)
 
    t0 = time.perf_counter()
    while GPIO.input(echo) == 0:
        if time.perf_counter() - t0 > ULTRA_TIMEOUT_SEC:
            return None
 
    pulse_start = time.perf_counter()
    while GPIO.input(echo) == 1:
        if time.perf_counter() - pulse_start > ULTRA_TIMEOUT_SEC:
            return None
 
    pulse_end = time.perf_counter()
    d = ((pulse_end - pulse_start) * 34300.0) / 2.0
    if d < 2 or d > 400:
        return None
    return float(d)
 
def read_distance_filtered(trig, echo):
    vals = []
    for _ in range(ULTRA_SAMPLES):
        v = read_distance_cm(trig, echo)
        if v is not None:
            vals.append(v)
        time.sleep(ULTRA_GAP_SEC)
    if not vals:
        return None
    return float(statistics.median(vals))
 
def dist_to_fullness_percent(dist_cm, dmin, dmax):
    if dist_cm is None:
        return None
    d = max(dmin, min(dmax, dist_cm))
    empty = (d - dmin) / (dmax - dmin) * 100.0
    full = 100.0 - empty
    return float(max(0.0, min(100.0, full)))
 
cred = credentials.Certificate(FIREBASE_CRED_JSON)
firebase_admin.initialize_app(cred, {"databaseURL": FIREBASE_DB_URL})
 
ref_capture = db.reference(FB_CMD_CAPTURE)
ref_stopall = db.reference(FB_CMD_STOPALL)
ref_status = db.reference("status")
 
def fb_update(path, data):
    try:
        db.reference(path).update(data)
    except:
        pass
 
def fb_set(path, value):
    try:
        db.reference(path).set(value)
    except:
        pass
 
def frame_to_jpeg_base64(frame):
    img = frame
    h, w = img.shape[:2]
    mw, mh = IMAGE_MAX_DIM
    if w > mw or h > mh:
        img = cv2.resize(img, (mw, mh), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), int(IMAGE_JPEG_QUALITY)])
    if not ok:
        return None, None
    jpg_bytes = buf.tobytes()
    b64 = base64.b64encode(jpg_bytes).decode("ascii")
    meta = {
        "ts": int(time.time()),
        "w": int(img.shape[1]),
        "h": int(img.shape[0]),
        "q": int(IMAGE_JPEG_QUALITY),
        "bytes": int(len(jpg_bytes)),
    }
    return b64, meta
 
model = YOLO(MODEL_PATH)
 
picam2 = Picamera2()
picam2.configure(picam2.create_preview_configuration(main={"format": "RGB888", "size": (640, 480)}))
picam2.start()
time.sleep(0.3)
 
stop_event = threading.Event()
camera_busy = threading.Event()
 
def yolo_best_label(frame):
    results = model.predict(source=frame, imgsz=IMGSZ, conf=CONF_THRES, verbose=False)
    if not results or results[0].boxes is None or len(results[0].boxes) == 0:
        return None, None, None
    boxes = results[0].boxes
    confs = boxes.conf.detach().cpu().numpy()
    i = int(np.argmax(confs))
    cls_id = int(boxes.cls[i].detach().cpu().numpy())
    conf = float(boxes.conf[i].detach().cpu().numpy())
    xyxy = boxes.xyxy[i].detach().cpu().numpy().astype(int)
    label = model.names.get(cls_id, str(cls_id))
    return label, conf, xyxy
 
def decide_from_burst(frames_results):
    labels = [x[0] for x in frames_results if x[0] is not None]
    if labels:
        counts = {}
        for l in labels:
            counts[l] = counts.get(l, 0) + 1
        best_label = max(counts, key=counts.get)
        if counts[best_label] >= STABLE_MIN_VOTES:
            return best_label, "vote"
    if not FALLBACK_TO_BEST_CONF:
        return None, "none"
    best = None
    for (label, conf, xyxy) in frames_results:
        if label is None or conf is None:
            continue
        if best is None or conf > best[1]:
            best = (label, conf, xyxy)
    if best is None:
        return None, "none"
    return best[0], "conf"
 
def ultrasonic_loop():
    last_r = None
    last_l = None
    last_r_pct = None
    last_l_pct = None
 
    while not stop_event.is_set():
        d_r = read_distance_filtered(RIGHT_TRIG, RIGHT_ECHO)
        if d_r is not None:
            last_r = d_r
            last_r_pct = dist_to_fullness_percent(d_r, RIGHT_BIN_MIN_DIST_CM, RIGHT_BIN_MAX_DIST_CM)
 
        d_l = read_distance_filtered(LEFT_TRIG, LEFT_ECHO)
        if d_l is not None:
            last_l = d_l
            last_l_pct = dist_to_fullness_percent(d_l, LEFT_BIN_MIN_DIST_CM, LEFT_BIN_MAX_DIST_CM)
 
        fb_update("status", {
            "bins": {
                "right": {
                    "distanceCm": float(last_r) if last_r is not None else None,
                    "fullnessPercent": float(last_r_pct) if last_r_pct is not None else None,
                },
                "left": {
                    "distanceCm": float(last_l) if last_l is not None else None,
                    "fullnessPercent": float(last_l_pct) if last_l_pct is not None else None,
                }
            },
            "lastUltrasonicAt": int(time.time())
        })
 
        time.sleep(ULTRA_INTERVAL_SEC)
 
def handle_capture():
    if camera_busy.is_set():
        return
 
    camera_busy.set()
    fb_update("status", {"cameraBusy": True})
 
    try:
        burst = []
        first_frame = None
 
        for i in range(CAPTURE_FRAMES):
            frame = picam2.capture_array()
            if first_frame is None:
                first_frame = frame
            label, conf, xyxy = yolo_best_label(frame)
            burst.append((label, conf, xyxy))
            time.sleep(CAPTURE_GAP_SEC)
 
        final_label, method = decide_from_burst(burst)
        final_key = norm_label(final_label)
        direction = CLASS_MAP.get(final_key, "none")
        
        last_label = burst[-1][0]
        last_conf = burst[-1][1]
 
        fb_update("status", {
            "lastPrediction": {
                "label": last_label if last_label is not None else "none",
                "confidence": float(last_conf) if last_conf is not None else 0.0,
                "ts": int(time.time())
            },
            "decision": {
                "label": final_label if final_label is not None else "none",
                "direction": direction,
                "method": method,
                "ts": int(time.time())
            }
        })
 
        if IMAGE_SEND_ENABLED and first_frame is not None:
            b64, meta = frame_to_jpeg_base64(first_frame)
            if b64 is not None:
                fb_set("status/lastImageBase64", b64)
                fb_set("status/lastImageMeta", meta)
 
        if final_label is not None and direction != "none":
            servo_act(direction)
 
 
    except Exception as e:
        fb_update("status", {"errors": {"lastError": str(e), "ts": int(time.time())}})
    finally:
        try:
            ref_capture.set(False)
        except:
            pass
        camera_busy.clear()
        fb_update("status", {"cameraBusy": False})
 
def firebase_poll_loop():
    fb_set(FB_CMD_CAPTURE, False)
    fb_set(FB_CMD_STOPALL, False)
    fb_update("status", {"cameraBusy": False})
 
    while not stop_event.is_set():
        try:
            if ref_stopall.get() is True:
                stop_event.set()
                break
            if ref_capture.get() is True:
                handle_capture()
        except Exception as e:
            fb_update("status", {"errors": {"lastError": str(e), "ts": int(time.time())}})
        time.sleep(0.2)
 
set_servo_angle(SERVO_CENTER)
 
t1 = threading.Thread(target=ultrasonic_loop, daemon=True)
t2 = threading.Thread(target=firebase_poll_loop, daemon=True)
t1.start()
t2.start()
 
try:
    while not stop_event.is_set():
        time.sleep(0.5)
except KeyboardInterrupt:
    pass
finally:
    stop_event.set()
    try:
        fb_update("status", {"cameraBusy": False})
    except:
        pass
    try:
        picam2.stop()
    except:
        pass
    try:
        servo.stop()
    except:
        pass
    GPIO.cleanup()