import io, os, time, json, random, socketserver, threading, warnings
from http import server
from urllib.parse import urlparse, parse_qs
from threading import Condition
import numpy as np
from gpiozero import OutputDevice, DistanceSensor, DigitalInputDevice
from picamera2 import Picamera2, MappedArray
from libcamera import Transform
from picamera2.encoders import JpegEncoder
from picamera2.outputs import FileOutput

warnings.filterwarnings("ignore")

try:
    import cv2
except ImportError:
    cv2 = None

IN1, IN2, IN3, IN4 = 17, 27, 22, 9
LEFT_INVERT = False
RIGHT_INVERT = False
TRIG, ECHO = 24, 25
NEAR_PIN = 16
NEAR_ACTIVE_HIGH = True
STOP_CM = 25
GUARD_CM = 15
BACK_SEC = 0.4
TURN_SEC = 0.7
WATCHDOG_SEC = 0.4
SAFETY_IN_MANUAL = True
AI_ENABLED = True
CONF_MIN = 0.5
AI_PERIOD = 0.1
SSD_ENABLED = True
SSD_PERIOD = 1.0
LIVING_CONFIRM = 2
FLIP_180 = True
FIRE_ENABLED = True
FIRE_MIN_FRAC = 0.006
FIRE_HSV_LOW = (0, 110, 170)
FIRE_HSV_HIGH = (35, 255, 255)
FIRE_FLICKER = 0.15
FIRE_NEED = 2
FOCAL_PX = 450
PORT = 8000

MAIN_W, MAIN_H = 640, 480
LORES_W, LORES_H = 320, 240
HOME = os.path.expanduser("~")

CLASSES = ["background", "aeroplane", "bicycle", "bird", "boat", "bottle", "bus",
           "car", "cat", "chair", "cow", "diningtable", "dog", "horse", "motorbike",
           "person", "pottedplant", "sheep", "sofa", "train", "tvmonitor"]
LIVING = {"bird", "cat", "cow", "dog", "horse", "person", "sheep", "face"}
UA = {"aeroplane": "літак", "bicycle": "велосипед", "bird": "птах", "boat": "човен",
      "bottle": "пляшка", "bus": "автобус", "car": "автомобіль", "cat": "кіт",
      "chair": "стілець", "cow": "корова", "diningtable": "стіл", "dog": "собака",
      "horse": "кінь", "motorbike": "мотоцикл", "person": "людина",
      "pottedplant": "рослина", "sheep": "вівця", "sofa": "диван", "train": "потяг",
      "tvmonitor": "монітор", "face": "обличчя", "fire": "вогонь"}
HEIGHT_CM = {"person": 170, "cat": 25, "dog": 50, "horse": 160, "cow": 140,
             "sheep": 70, "bird": 15}

front = DistanceSensor(echo=ECHO, trigger=TRIG, max_distance=2.0, queue_len=5)
near = DigitalInputDevice(NEAR_PIN, pull_up=None, active_state=NEAR_ACTIVE_HIGH)


def front_cm():
    try:
        return round(front.distance * 100)
    except Exception:
        return 200


def front_blocked(limit):
    return front_cm() < limit or near.is_active


l_fwd, l_back = OutputDevice(IN1), OutputDevice(IN2)
r_fwd, r_back = OutputDevice(IN3), OutputDevice(IN4)

DIRS = {
    'f': (1, 1),
    'b': (-1, -1),
    'l': (-1, 1),
    'r': (1, -1),
    's': (0, 0),
}

mode = 'manual'
last_cmd = 0.0
moving = False


def set_side(fwd, back, v, invert):
    if invert:
        v = -v
    if v > 0:
        back.off(); fwd.on()
    elif v < 0:
        fwd.off(); back.on()
    else:
        fwd.off(); back.off()


def set_motors(left, right):
    set_side(l_fwd, l_back, left, LEFT_INVERT)
    set_side(r_fwd, r_back, right, RIGHT_INVERT)


def drive(d):
    global last_cmd, moving
    set_motors(*DIRS[d])
    last_cmd = time.time()
    moving = d != 's'


def set_mode(m):
    global mode, moving
    mode = m
    moving = False
    set_motors(0, 0)


def watchdog():
    while True:
        if mode == 'manual' and moving and time.time() - last_cmd > WATCHDOG_SEC:
            drive('s')
        time.sleep(0.05)


def first_existing(paths):
    for p in paths:
        if os.path.exists(p):
            return p
    return None


def load_cascade(name):
    dirs = [getattr(getattr(cv2, 'data', None), 'haarcascades', None),
            '/usr/share/opencv4/haarcascades', '/usr/share/opencv/haarcascades', HOME]
    for d in dirs:
        if d and os.path.exists(os.path.join(d, name)):
            cc = cv2.CascadeClassifier(os.path.join(d, name))
            if not cc.empty():
                return cc
    return None


backend = "off"
net = None
face_cc = None
cat_cc = None

if AI_ENABLED and cv2 is not None:
    cv2.setNumThreads(1)
    proto = first_existing([os.path.join(HOME, "MobileNetSSD_deploy.prototxt"),
                            os.path.join(HOME, "MobileNetSSD_deploy.prototxt.txt")])
    weights = first_existing([os.path.join(HOME, "MobileNetSSD_deploy.caffemodel")])
    if proto and weights and SSD_ENABLED:
        try:
            net = cv2.dnn.readNetFromCaffe(proto, weights)
        except Exception as e:
            print("Не вдалося завантажити модель:", e)
    face_cc = load_cascade("haarcascade_frontalface_default.xml")
    if net is None:
        cat_cc = load_cascade("haarcascade_frontalcatface.xml")
    parts = []
    if net is not None:
        parts.append("MobileNet-SSD")
    if face_cc is not None or cat_cc is not None:
        parts.append("Haar")
    if FIRE_ENABLED:
        parts.append("fire")
    if parts:
        backend = "+".join(parts)

print("ШІ:", backend)

detections = []
alive_until = 0.0
fire_until = 0.0
prev_fire_mask = None
fire_hits = 0
fire_dbg = (0.0, 0.0, 0)
last_ssd = []
last_face = []
latest_bgr = None
ai_ms = 0
ssd_ms = 0
living_hits = 0


def alive():
    return time.time() < alive_until


def dnn_detect(bgr):
    blob = cv2.dnn.blobFromImage(cv2.resize(bgr, (300, 300)), 0.007843, (300, 300), 127.5)
    net.setInput(blob)
    out = net.forward()
    found = []
    for i in range(out.shape[2]):
        conf = float(out[0, 0, i, 2])
        if conf < CONF_MIN:
            continue
        idx = int(out[0, 0, i, 1])
        if idx <= 0 or idx >= len(CLASSES):
            continue
        x1 = max(0, int(out[0, 0, i, 3] * MAIN_W))
        y1 = max(0, int(out[0, 0, i, 4] * MAIN_H))
        x2 = min(MAIN_W, int(out[0, 0, i, 5] * MAIN_W))
        y2 = min(MAIN_H, int(out[0, 0, i, 6] * MAIN_H))
        if x2 - x1 <= 0 or y2 - y1 <= 0:
            continue
        found.append((x1, y1, x2 - x1, y2 - y1, CLASSES[idx], conf))
    return found


def box(x, y, w, h, name, conf):
    k = MAIN_W / LORES_W
    return (int(x * k), int(y * k), int(w * k), int(h * k), name, conf)


def haar_detect(bgr):
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)
    found = []
    if face_cc is not None:
        for (x, y, w, h) in face_cc.detectMultiScale(gray, 1.1, 4, minSize=(24, 24)):
            found.append(box(x, y, w, h, "face", 1.0))
    if cat_cc is not None:
        for (x, y, w, h) in cat_cc.detectMultiScale(gray, 1.2, 6, minSize=(30, 30)):
            found.append(box(x, y, w, h, "cat", 1.0))
    return found


def fire_detect(bgr):
    global prev_fire_mask, fire_hits, fire_dbg
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, FIRE_HSV_LOW, FIRE_HSV_HIGH)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    area = cv2.countNonZero(mask)
    frac = area / mask.size
    flick = 0.0
    if prev_fire_mask is not None and frac >= FIRE_MIN_FRAC:
        diff = cv2.countNonZero(cv2.bitwise_xor(mask, prev_fire_mask))
        flick = diff / max(1, area)
    prev_fire_mask = mask
    if frac >= FIRE_MIN_FRAC and flick >= FIRE_FLICKER:
        fire_hits = min(fire_hits + 1, FIRE_NEED + 2)
    else:
        fire_hits = max(0, fire_hits - 1)
    fire_dbg = (round(frac * 100, 2), round(flick, 2), fire_hits)
    found = []
    if fire_hits >= FIRE_NEED:
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if cnts:
            x, y, w, h = cv2.boundingRect(max(cnts, key=cv2.contourArea))
            found.append(box(x, y, w, h, "fire", min(1.0, frac * 10)))
    return found


def ai_loop():
    global detections, alive_until, fire_until, last_face, latest_bgr, ai_ms, living_hits
    while True:
        t0 = time.time()
        try:
            yuv = np.ascontiguousarray(picam2.capture_array("lores"))
            bgr = cv2.cvtColor(yuv, cv2.COLOR_YUV2BGR_I420)
            latest_bgr = bgr
        except Exception as e:
            print("ШІ (камера):", e)
            time.sleep(0.5)
            continue
        fire_found = []
        if FIRE_ENABLED:
            try:
                fire_found = fire_detect(bgr)
            except Exception as e:
                print("ШІ (вогонь):", e)
        try:
            if face_cc is not None or cat_cc is not None:
                last_face = haar_detect(bgr)
        except Exception as e:
            print("ШІ:", e)
        found = fire_found + last_ssd + last_face
        detections = found
        if any(d[4] in LIVING for d in found):
            living_hits += 1
            if living_hits >= LIVING_CONFIRM:
                alive_until = time.time() + 1.5
        else:
            living_hits = 0
        if fire_found:
            fire_until = time.time() + 1.5
        ai_ms = int((time.time() - t0) * 1000)
        time.sleep(AI_PERIOD)


def ssd_loop():
    global last_ssd, ssd_ms
    while True:
        frame = latest_bgr
        if frame is not None:
            t0 = time.time()
            try:
                last_ssd = dnn_detect(frame)
            except Exception as e:
                print("ШІ (SSD):", e)
            ssd_ms = int((time.time() - t0) * 1000)
        time.sleep(SSD_PERIOD)


def estimate_cm(name, h_px):
    real = HEIGHT_CM.get(name)
    if not real or h_px <= 0:
        return None
    return int(real * FOCAL_PX / h_px)


def draw(request):
    current = detections
    if not current:
        return
    with MappedArray(request, "main") as m:
        for (x, y, w, h, name, conf) in current:
            if name == "fire":
                color = (0, 128, 255, 255)
            else:
                color = (255, 0, 0, 255) if name in LIVING else (0, 200, 0, 255)
            cv2.rectangle(m.array, (x, y), (x + w, y + h), color, 2)
            text = f"{name} {int(conf * 100)}%"
            dist = estimate_cm(name, h)
            if dist:
                text += f" ~{dist}cm"
            cv2.putText(m.array, text, (x, max(15, y - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)


def autopilot():
    stuck = 0
    while True:
        if mode != 'auto':
            stuck = 0
            time.sleep(0.1)
            continue
        if alive():
            set_motors(0, 0)
            time.sleep(0.2)
            continue
        if front_blocked(STOP_CM):
            set_motors(0, 0)
            time.sleep(0.15)
            t_end = time.time() + BACK_SEC
            while mode == 'auto' and time.time() < t_end:
                set_motors(-1, -1)
                time.sleep(0.05)
            if mode == 'auto':
                set_motors(0, 0)
            stuck = min(stuck + 1, 4)
            left, right = random.choice([DIRS['l'], DIRS['r']])
            t_end = time.time() + TURN_SEC * (1 + 0.5 * stuck)
            while mode == 'auto' and time.time() < t_end:
                set_motors(left, right)
                time.sleep(0.05)
            if mode == 'auto':
                set_motors(0, 0)
        else:
            stuck = 0
            set_motors(1, 1)
            time.sleep(0.1)


def status():
    current = detections
    living = [f"{UA.get(d[4], d[4])} {int(d[5] * 100)}%" for d in current if d[4] in LIVING]
    seen = [f"{UA.get(d[4], d[4])} {int(d[5] * 100)}%" for d in current if d[4] not in LIVING]
    return {"mode": mode, "front": front_cm(), "near": near.is_active,
            "alive": alive(), "fire": time.time() < fire_until,
            "living": living, "seen": seen, "ai": backend,
            "ai_ms": ai_ms, "ssd_ms": ssd_ms, "fire_dbg": fire_dbg}


PAGE = r"""<!DOCTYPE html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,user-scalable=no">
<style>
body{margin:0;background:#000;color:#fff;font-family:sans-serif;user-select:none;-webkit-user-select:none;touch-action:pan-y}
img{width:100%;display:block}
#alarm{display:none;background:#c00;padding:10px;text-align:center;font-weight:bold}
.info{padding:8px 12px 40px;font-size:15px;line-height:1.5}
.pad{display:grid;grid-template-columns:repeat(3,1fr);gap:8px;padding:10px;max-width:420px;margin:auto}
button{height:70px;font-size:28px;border:0;border-radius:12px;background:#333;color:#fff;touch-action:none}
button:active{background:#2a7}
.stop{background:#a22}
#auto{display:block;width:calc(100% - 20px);max-width:400px;margin:8px auto 20px;height:56px;font-size:18px}
</style></head><body>
<img src="stream.mjpg">
<div id="alarm"></div>
<button id="auto">АВТОПІЛОТ</button>
<div class="pad">
<span></span><button data-d="f">&#9650;</button><span></span>
<button data-d="l">&#9664;</button><button class="stop" data-d="s">&#9632;</button><button data-d="r">&#9654;</button>
<span></span><button data-d="b">&#9660;</button><span></span>
</div>
<div class="info">Режим: <b id="mode">-</b> | Спереду (HC-SR04): <b id="front">-</b> см<br>
Ближній датчик (E18): <b id="near">-</b><br>
ШІ: <b id="ai">-</b> (цикл <b id="aims">-</b> мс, SSD <b id="ssdms">-</b> мс)<br>
Вогонь (частка % / мерехтіння / підтвердж.): <b id="fdbg">-</b><br>
Бачу: <b id="seen">-</b></div>
<script>
let timer=null, curMode='manual';
function send(d){fetch('/move?d='+d).catch(()=>{});}
function stop(sendStop=true){if(timer){clearInterval(timer);timer=null;}if(sendStop)send('s');}
function start(d){stop(false);send(d);if(d!=='s')timer=setInterval(()=>send(d),150);}
document.querySelectorAll('button[data-d]').forEach(b=>{
  const d=b.dataset.d;
  b.addEventListener('pointerdown',e=>{e.preventDefault();start(d);});
  ['pointerup','pointercancel','pointerleave'].forEach(ev=>
    b.addEventListener(ev,()=>{if(d!=='s')stop();}));
  b.addEventListener('contextmenu',e=>e.preventDefault());
});
document.getElementById('auto').addEventListener('click',()=>{
  fetch('/mode?m='+(curMode==='auto'?'manual':'auto'));
});
const keys={w:'f',s:'b',a:'l',d:'r',' ':'s'};
let down=null;
addEventListener('keydown',e=>{const d=keys[e.key.toLowerCase()];if(d&&down!==d){down=d;start(d);}});
addEventListener('keyup',e=>{if(keys[e.key.toLowerCase()]){down=null;stop();}});
function $(id){return document.getElementById(id);}
function upd(){
  fetch('/status').then(r=>r.json()).then(s=>{
    curMode=s.mode;
    $('mode').textContent=s.mode==='auto'?'АВТОПІЛОТ':'РУЧНИЙ';
    $('auto').textContent=s.mode==='auto'?'ВИМКНУТИ АВТОПІЛОТ':'УВІМКНУТИ АВТОПІЛОТ';
    $('front').textContent=s.front;
    $('near').textContent=s.near?'ПЕРЕШКОДА':'вільно';
    $('ai').textContent=s.ai;
    $('aims').textContent=s.ai_ms;
    $('ssdms').textContent=s.ssd_ms;
    $('fdbg').textContent=s.fire_dbg.join(' / ');
    $('seen').textContent=s.seen.length?s.seen.join(', '):'-';
    const a=$('alarm');
    if(s.fire){a.style.display='block';a.textContent='УВАГА: схоже на вогонь!';}
    else if(s.alive){a.style.display='block';a.textContent='ТРИВОГА: '+(s.living.length?s.living.join(', '):'жива істота');}
    else{a.style.display='none';}
  }).catch(()=>{});
}
setInterval(upd,500);upd();
</script></body></html>"""


class StreamingOutput(io.BufferedIOBase):
    def __init__(self):
        self.frame = None
        self.condition = Condition()

    def write(self, buf):
        with self.condition:
            self.frame = buf
            self.condition.notify_all()


class Handler(server.BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def reply(self, body, ctype='text/plain'):
        data = body.encode() if isinstance(body, str) else body
        self.send_response(200)
        self.send_header('Content-Type', ctype)
        self.send_header('Content-Length', str(len(data)))
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        url = urlparse(self.path)
        q = parse_qs(url.query)
        if url.path == '/':
            self.reply(PAGE, 'text/html; charset=utf-8')
        elif url.path == '/status':
            self.reply(json.dumps(status()), 'application/json')
        elif url.path == '/mode':
            set_mode('auto' if q.get('m', [''])[0] == 'auto' else 'manual')
            self.reply('ok')
        elif url.path == '/move':
            d = q.get('d', ['s'])[0]
            if d not in DIRS:
                d = 's'
            if mode == 'auto':
                set_mode('manual')
            if SAFETY_IN_MANUAL:
                if d == 'f' and front_blocked(GUARD_CM):
                    d = 's'
            drive(d)
            self.reply('ok')
        elif url.path == '/stream.mjpg':
            self.send_response(200)
            self.send_header('Content-Type', 'multipart/x-mixed-replace; boundary=FRAME')
            self.end_headers()
            try:
                while True:
                    with output.condition:
                        output.condition.wait()
                        frame = output.frame
                    self.wfile.write(b'--FRAME\r\n')
                    self.send_header('Content-Type', 'image/jpeg')
                    self.send_header('Content-Length', len(frame))
                    self.end_headers()
                    self.wfile.write(frame)
                    self.wfile.write(b'\r\n')
            except Exception:
                pass
        else:
            self.send_error(404)


class Server(socketserver.ThreadingMixIn, server.HTTPServer):
    allow_reuse_address = True
    daemon_threads = True


picam2 = Picamera2()
picam2.configure(picam2.create_video_configuration(
    main={"size": (MAIN_W, MAIN_H)},
    lores={"size": (LORES_W, LORES_H), "format": "YUV420"},
    transform=Transform(hflip=FLIP_180, vflip=FLIP_180)))

if backend != "off":
    picam2.pre_callback = draw

output = StreamingOutput()
picam2.start_recording(JpegEncoder(), FileOutput(output))

threading.Thread(target=watchdog, daemon=True).start()
threading.Thread(target=autopilot, daemon=True).start()
if backend != "off":
    threading.Thread(target=ai_loop, daemon=True).start()
    if net is not None:
        threading.Thread(target=ssd_loop, daemon=True).start()

try:
    print(f"Відкрий на телефоні: http://<IP-адреса-Pi>:{PORT}")
    Server(('', PORT), Handler).serve_forever()
finally:
    set_motors(0, 0)
    picam2.stop_recording()
