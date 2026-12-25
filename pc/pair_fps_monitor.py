"""Run the deployed pair in RAM and save frame intervals to the PC until RESET."""
import csv
import sys
from datetime import datetime
from pathlib import Path
import time
import serial
from serial.tools import list_ports
from pc.board_link import Board

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "pair360"
MIRROR = "--mirror" in sys.argv
SRC = """import sys,time,gc
time.sleep_ms(1300)
if '/sdcard' not in sys.path: sys.path.insert(0,'/sdcard')
import t3627cfcbc5fb as tp
tp.TO_IDE = MIRROR_MODE
if tp.TO_IDE:
    lcd = tp.Display
    class MirrorLCD:
        ST7701 = lcd.ST7701
        @staticmethod
        def init(*args, **kw):
            kw['quality'] = 66
            lcd.init(*args, **kw)
        @staticmethod
        def show_image(frame):
            lcd.show_image(frame)
        @staticmethod
        def deinit():
            lcd.deinit()
    tp.Display = MirrorLCD
def getcam(**kwargs):
 for w,h,fps in ((1280,960,60),(1280,960,90),(1920,1080,30)):
  for idx in (2,1,0):
   try:
    cam=tp_base(id=idx,width=w,height=h,fps=fps)
    print('DETECTED',idx,w,h,fps)
    return cam
   except Exception as e:print('FAILED',idx,w,h,fps,e)
   time.sleep_ms(220)
   gc.collect()
 raise RuntimeError('No sensor detected')
tp_base=tp.Sensor
class Selected:
 RGB565=tp_base.RGB565
 def __init__(self,**kwargs):self.cam=getcam(**kwargs)
 def __getattr__(self,k):return getattr(self.cam,k)
tp.Sensor=Selected
screen_test = SCREEN_TEST
direct = DIRECT_MODE
measure = tp.PairIO.measure
def inspect_frame(self,frame):
    if direct:
        return dict(status='ok',original_status='direct',leaf_px=None,green_px=None,green_pct=None)
    info = measure(self,frame)
    info['original_status'] = info['status']
    if screen_test:
        info['status'] = 'ok'
    return info
tp.PairIO.measure = inspect_frame
if screen_test or direct:
    for key in tp.NAMES:
        tp.NAMES[key] = ('直拍 ' if direct else '屏测 ') + tp.NAMES[key]
display = tp.PairIO.display
score = tp.PairIO.score
calls = [0,0,0]
timing = [0,0]
def scored(self):
    val = score(self)
    calls[self.active] += 1
    return val
def measured(self,frame,metrics,result,fresh):
    display(self,frame,metrics,result,fresh)
    now = time.ticks_ms()
    n = timing[0]
    delta = time.ticks_diff(now, timing[1]) if n else 0
    timing[0] = n + 1
    timing[1] = now
    print('SAMPLE', n+1, delta, calls[1], calls[2], result[0], int(fresh), gc.mem_free(), metrics['original_status'],result[1],result[2])
tp.PairIO.score = scored
tp.PairIO.display = measured
""".replace("SCREEN_TEST", str("--screen-test" in sys.argv)).replace("DIRECT_MODE", str("--direct" in sys.argv)).replace("MIRROR_MODE", str(MIRROR)).encode()
if "--direct" in sys.argv and "--screen-test" in sys.argv:
    raise SystemExit("Choose one capture mode")
FAST = "--fast" in sys.argv
if FAST:
    SRC += (ROOT / "deploy/K230D_KPU_manual.py").read_bytes()
else:
    SRC += b"tp.run('/sdcard')\n"
if len(SRC) % 64 == 0:
    SRC += b"\n"


def monitor(link, view=None):
    link.serial.timeout = .85 if view else 1
    if view and hasattr(link.serial, "set_buffer_size"):
        try:
            link.serial.set_buffer_size(rx_size=262144, tx_size=16384)
        except (OSError, NotImplementedError):
            pass
    if link.query(135, 4) != bytes(4):
        return "开发板正忙，请重新启动展示窗口"
    link.output()
    OUT.mkdir(parents=True, exist_ok=True)
    prefix = "fps_fast_" if FAST else "fps_"
    name = OUT / datetime.now().strftime(prefix + "%Y%m%d_%H%M%S.csv")
    with name.open("x", newline="", encoding="utf-8") as fp:
        writer = csv.writer(fp)
        columns = ["pc_time","frame","interval_ms","avg_fps","health_runs","symptom_runs","display","fresh","heap_free","framing","unhealthy","lesion","screen_test"]
        timings = ["prepare_ms","health_load_ms","health_score_ms","symptom_load_ms","symptom_score_ms"] if FAST else []
        writer.writerow(columns + timings)
        profile = []
        print(name, flush=True)
        if view:
            if view.closed.is_set():
                return
            view.status = "已连接，正在启动摄像头和双模型"
        link.send(5, SRC)
        elapsed = 0
        partial = ""
        last = 0
        first = 0
        requested = 0
        while True:
            if view:
                if view.closed.wait(.035 if last else .15):
                    link.send(6)
                    for _ in range(12):
                        time.sleep(.1)
                        if link.query(135, 4) == bytes(4):
                            break
                    return
            else:
                time.sleep(.4)
            try:
                partial += link.output()
            except RuntimeError as exc:
                if view and view.resync(link, exc):
                    partial, profile = "", []
                    continue
                raise
            *lines, partial = partial.split("\n")
            for line in lines:
                fields = line.split()
                if FAST and len(fields) == 6 and fields[0] == "PROFILE_MS":
                    profile = fields[1:]
                    continue
                if len(fields) != 11 or fields[0] != "SAMPLE":
                    if line.strip():
                        print(line.strip().replace("\x00",""),flush=True)
                    continue
                _, n, dt, health, symptoms, label, fresh, heap, framing, gate, lesion = fields
                try:
                    n, dt = int(n), int(dt)
                    int(health), int(symptoms)
                    if profile:
                        profile = list(map(int, profile))
                except ValueError:
                    profile = []
                    continue
                if not last or n != last+1 or dt <= 0:
                    first, elapsed = n, 0
                else:
                    elapsed += dt
                avg = round((n-first)*1000 / elapsed, 3) if elapsed else ""
                last = n
                if view:
                    view.sample(n, dt, label, health, symptoms, gate, lesion,
                                fresh == "1", profile)
                row = [datetime.now().isoformat(timespec="milliseconds"), n, dt, avg, health, symptoms, label, fresh, heap, framing, gate, lesion, int("--screen-test" in sys.argv)]
                writer.writerow(row + (profile if profile and fresh == "1" else [""] * len(timings)))
                profile = []
                fp.flush()
                if n == 1 or n % 20 == 0 or fresh == '1':
                    print(n, avg, label, health, symptoms, flush=True)
            state = link.query(135,4)
            if state == bytes(4):
                print("Stopped",partial,link.output(), flush=True)
                return "板端程序已停止，按 RESET 返回原厂菜单"
            if view and state != bytes([1,0,0,0]):
                if view.resync(link, "incomplete script status"):
                    partial, profile = "", []
                    continue
                raise RuntimeError("Lost board status")
            if view and last > requested:
                requested = last
                try:
                    view.receive(link)
                except RuntimeError as exc:
                    if not view.resync(link, exc):
                        raise
                    partial, profile = "", []


def connect(view=None):
    print("Waiting for RESET",flush=True)
    detached = False
    until = time.monotonic()+900
    while time.monotonic() < until:
        if view and view.closed.is_set():
            return
        ports = [p for p in list_ports.comports() if p.vid == 0x1209 and p.pid == 0xabd1]
        if not ports:
            detached = True
            if view:
                view.status = "等待 USB 连接，请接入侧边 USB 数据线"
        elif view and not detached:
            view.status = "请按一下板子 RESET，保持 USB 连接"
        elif detached and len(ports) == 1:
            launched = False
            try:
                with serial.Serial(ports[0].device, 12000000, timeout=.06, write_timeout=.3) as port:
                    link = Board.__new__(Board)
                    link.serial = port
                    for i in range(50):
                        if view and view.closed.is_set():
                            return
                        state = link.query(135,4)
                        if state == bytes(4):
                            time.sleep(.35)
                            port.reset_input_buffer()
                            if link.query(135,4) == bytes(4) and b'CanMV K230D ATK-DNK230D' in link.query(131,64):
                                launched = True
                                return monitor(link, view)
                        elif state == bytes([1,0,0,0]) and i in (0,1,3,8,15,26):
                            link.send(6)
                        time.sleep(.055)
                    print("Menu busy", flush=True)
                    if view:
                        detached = False
                        view.status = "请按一下板子 RESET，保持 USB 连接"
                        continue
                    return
            except (OSError, RuntimeError) as error:
                if launched:
                    print("Disconnected",error,flush=True)
                    return "连接已中断，请检查 USB 并重新打开窗口"
                if view:
                    view.status = "正在连接，请关闭其他占用串口的程序"
        time.sleep(.04)
    return "等待连接超时，请重新打开窗口"


if __name__ == "__main__":
    if MIRROR:
        from pc.live_view import show
        show(connect)
    else:
        connect()
