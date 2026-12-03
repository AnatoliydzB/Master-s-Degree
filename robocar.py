import io, os, time, json, random, socketserver, threading, warnings
from http import server
from urllib.parse import urlparse, parse_qs
from threading import Condition
import numpy as np
from gpiozero import OutputDevice, DistanceSensor, DigitalInputDevice
from picamera2 import Picamera2, MappedArray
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
REAR_LEFT_PIN, REAR_RIGHT_PIN = 5, 6
STOP_CM = 25
GUARD_CM = 15
BACK_SEC = 0.6
TURN_SEC = 0.7
WATCHDOG_SEC = 0.4
SAFETY_IN_MANUAL = True
AI_ENABLED = True
CONF_MIN = 0.5
AI_PERIOD = 0.1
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
      "tvmonitor": "монітор", "face": "обличчя"}
HEIGHT_CM = {"person": 170, "cat": 25, "dog": 50, "horse": 160, "cow": 140,
             "sheep": 70, "bird": 15}

front = DistanceSensor(echo=ECHO, trigger=TRIG, max_distance=2.0, queue_len=5)
rear_l = DigitalInputDevice(REAR_LEFT_PIN, pull_up=None, active_state=False)
rear_r = DigitalInputDevice(REAR_RIGHT_PIN, pull_up=None, active_state=False)


def front_cm():
    try:
        return round(front.distance * 100)
    except Exception:
        return 200


def rear_blocked():
    return rear_l.is_active or rear_r.is_active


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
            '/usr/share/opencv4/haarcascades', '/usr/share/opencv/haarcascades']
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
    cv2.setNumThreads(2)
    proto = first_existing([os.path.join(HOME, "MobileNetSSD_deploy.prototxt"),
                            os.path.join(HOME, "MobileNetSSD_deploy.prototxt.txt")])
    weights = first_existing([os.path.join(HOME, "MobileNetSSD_deploy.caffemodel")])
    if proto and weights:
        try:
            net = cv2.dnn.readNetFromCaffe(proto, weights)
            backend = "MobileNet-SSD"
        except Exception as e:
            print("Не вдалося завантажити модель:", e)
    if backend == "off":
        face_cc = load_cascade("haarcascade_frontalface_default.xml")
        cat_cc = load_cascade("haarcascade_frontalcatface.xml")
        if face_cc is not None or cat_cc is not None:
            backend = "Haar"

print("ШІ:", backend)

detections = []
alive_until = 0.0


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


def haar_detect(bgr):
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    k = MAIN_W // LORES_W
    found = []
    if face_cc is not None:
        for (x, y, w, h) in face_cc.detectMultiScale(gray, 1.2, 5, minSize=(30, 30)):
            found.append((x * k, y * k, w * k, h * k, "face", 1.0))
    if cat_cc is not None:
        for (x, y, w, h) in cat_cc.detectMultiScale(gray, 1.2, 6, minSize=(30, 30)):
            found.append((x * k, y * k, w * k, h * k, "cat", 1.0))
    return found


def ai_loop():
    global detections, alive_until
    while True:
        try:
            yuv = np.ascontiguousarray(picam2.capture_array("lores"))
            bgr = cv2.cvtColor(yuv, cv2.COLOR_YUV2BGR_I420)
            found = dnn_detect(bgr) if backend == "MobileNet-SSD" else haar_detect(bgr)
            detections = found
            if any(d[4] in LIVING for d in found):
                alive_until = time.time() + 1.5
        except Exception as e:
            print("ШІ:", e)
        time.sleep(AI_PERIOD)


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
        if front_cm() < STOP_CM:
            set_motors(0, 0)
            time.sleep(0.15)
            t_end = time.time() + BACK_SEC
            while mode == 'auto' and time.time() < t_end and not rear_blocked():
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
    return {"mode": mode, "front": front_cm(), "rl": rear_l.is_active,
            "rr": rear_r.is_active, "alive": alive(), "living": living,
            "seen": seen, "ai": backend}


PAGE = r"""<!DOCTYPE html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,user-scalable=no">
<style>
body{margin:0;background:#000;color:#fff;font-family:sans-serif;user-select:none;-webkit-user-select:none;touch-action:none}
img{width:100%;display:block}
#alarm{display:none;background:#c00;padding:10px;text-align:center;font-weight:bold}
.info{padding:8px 12px;font-size:15px;line-height:1.5}
.pad{display:grid;grid-template-columns:repeat(3,1fr);gap:8px;padding:10px;max-width:420px;margin:auto}
button{height:70px;font-size:28px;border:0;border-radius:12px;background:#333;color:#fff;touch-action:none}
button:active{background:#2a7}
.stop{background:#a22}
#auto{display:block;width:calc(100% - 20px);max-width:400px;margin:8px auto 20px;height:56px;font-size:18px}
</style></head><body>
<img src="stream.mjpg">
<div id="alarm"></div>
<div class="info">Режим: <b id="mode">-</b> | Спереду: <b id="front">-</b> см<br>
Ззаду ліворуч: <b id="rl">-</b> | праворуч: <b id="rr">-</b><br>
ШІ: <b id="ai">-</b><br>Бачу: <b id="seen">-</b></div>
<div class="pad">
<span></span><button data-d="f">&#9650;</button><span></span>
<button data-d="l">&#9664;</button><button class="stop" data-d="s">&#9632;</button><button data-d="r">&#9654;</button>
<span></span><button data-d="b">&#9660;</button><span></span>
</div>
<button id="auto">АВТОПІЛОТ</button>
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
    $('rl').textContent=s.rl?'ПЕРЕШКОДА':'вільно';
    $('rr').textContent=s.rr?'ПЕРЕШКОДА':'вільно';
    $('ai').textContent=s.ai;
    $('seen').textContent=s.seen.length?s.seen.join(', '):'-';
    const a=$('alarm');
    if(s.alive){a.style.display='block';a.textContent='ТРИВОГА: '+(s.living.length?s.living.join(', '):'жива істота');}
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
                if d == 'f' and front_cm() < GUARD_CM:
                    d = 's'
                if d == 'b' and rear_blocked():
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
    lores={"size": (LORES_W, LORES_H), "format": "YUV420"}))

if backend != "off":
    picam2.pre_callback = draw

output = StreamingOutput()
picam2.start_recording(JpegEncoder(), FileOutput(output))

threading.Thread(target=watchdog, daemon=True).start()
threading.Thread(target=autopilot, daemon=True).start()
if backend != "off":
    threading.Thread(target=ai_loop, daemon=True).start()

try:
    print(f"Відкрий на телефоні: http://<IP-адреса-Pi>:{PORT}")
    Server(('', PORT), Handler).serve_forever()
finally:
    set_motors(0, 0)
    picam2.stop_recording()
