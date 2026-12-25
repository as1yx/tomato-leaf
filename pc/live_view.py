"""Local CanMV LCD mirror. Only the USB worker touches the serial port."""
from collections import deque
from io import BytesIO
import struct
import threading
import time
import traceback
import tkinter as tk

from PIL import Image


def read_frame(link):
    header = link.query(0x81, 12)
    if len(header) != 12:
        raise RuntimeError("Incomplete USB frame header")
    width, height, size = struct.unpack("<III", header)
    if not size:
        return None
    if size > 2 * 1024 * 1024 or not 0 < width * height <= 1280 * 960:
        raise RuntimeError("Unexpected LCD frame size")
    data = link.query(0x82, size)
    if len(data) != size:
        raise RuntimeError(f"Incomplete USB frame {len(data)}/{size}")
    try:
        with Image.open(BytesIO(data), formats=["JPEG"]) as decoded:
            if decoded.width * decoded.height > 1280 * 960:
                raise RuntimeError("Unexpected JPEG dimensions")
            # ST7701 writeback on the BOX returns the physical panel, rotated clockwise.
            image = decoded.convert("RGB")
            if image.size == (480, 640):
                return image.transpose(Image.Transpose.ROTATE_90)
            return image
    except OSError:
        print("Skipped damaged JPEG", flush=True)
        return None


class Stream:
    def __init__(self):
        self.closed = threading.Event()
        self.status = "正在查找 K230D BOX"
        self.frame = None
        self.times = deque(maxlen=30)
        self.count = 0
        self.ended = False
        self.intervals = deque(maxlen=30)
        self.last = 0
        self.calls = (0, 0)
        self.cost = (None, None)
        self.stamp = ""
        self.stats = None
        self.retries = 0

    def resync(self, link, reason):
        """Firmware may abandon a JPEG after a short CDC write. Never decode its tail as telemetry."""
        self.retries += 1
        print("USB_RETRY", self.retries, reason, flush=True)
        self.status = "正在恢复画面，请保持 USB 连接"
        self.frame = None
        self.times.clear()
        self.intervals.clear()
        if self.retries > 4:
            return False
        for delay in (.06, .15, .3):
            if self.closed.wait(delay):
                return False
            link.serial.reset_input_buffer()
            ident = link.query(0x83, 64)
            if len(ident) == 64 and b"CanMV K230D ATK-DNK230D" in ident:
                if link.query(0x87, 4) == bytes([1,0,0,0]):
                    print("USB_RESYNC_OK", flush=True)
                    return True
        return False

    def sample(self, n, dt, label, health, symptoms, gate, lesion, fresh, profile):
        if self.last + 1 != n or dt <= 0:
            self.intervals.clear()
        elif self.last:
            self.intervals.append(dt)
        self.last = n
        board = 1000 * len(self.intervals) / sum(self.intervals) if self.intervals else None
        counts = int(health), int(symptoms)
        if fresh:
            self.stamp = time.strftime("%H:%M:%S")
        costs = list(self.cost)
        for i in range(2):
            if counts[i] != self.calls[i]:
                k = 1 + 2*i
                costs[i] = tuple(map(int, profile[k:k+2])) if fresh and len(profile) == 5 else None
        self.cost = tuple(costs)
        self.calls = counts
        # Commit immutable telemetry to the UI with the next decoded frame.
        self.stats = (label, scores(label, gate, lesion), self.stamp, board, counts, self.cost)
        if not self.frame:
            self.status = "摄像头已启动，等待首帧"

    def receive(self, link):
        image = read_frame(link)
        if image is None:
            return
        now = time.monotonic()
        self.retries = 0
        self.times.append(now)
        self.count += 1
        rate = (len(self.times)-1) / (now-self.times[0]) if len(self.times)>1 else None
        self.frame = (image, now, rate, self.stats)
        if len(self.times) == 1 or self.count % 50 == 0:
            print("USB_FRAME", self.count, image.size, round(rate or 0, 2), flush=True)

    def run(self, connect):
        try:
            self.status = connect(self) or "已结束"
        except Exception:
            traceback.print_exc()
            self.status = "接收失败，请检查 USB 连接并重新打开窗口"
        finally:
            self.ended = True


def scores(label, gate, lesion):
    """Stage A gives P(unhealthy), stage B gives P(lesion | routed)."""
    def probability(raw):
        try:
            value = float(raw)
            return value if 0 <= value <= 1 else None
        except (ValueError, TypeError):
            return None
    a, b = probability(gate), probability(lesion)
    if a is None or label not in ("healthy", "wilt", "lesion", "unhealthy"):
        return (None, None, None)
    if label not in ("wilt", "lesion") or b is None:
        return (1-a, None, None)
    return (1-a, 1-b, b)


def show(connect):
    from pc.live_dashboard import Dashboard
    root = tk.Tk()
    root.title("番茄叶片健康识别   |   K230D BOX")
    w = min(1400, root.winfo_screenwidth()-48, int((root.winfo_screenheight()-106)*1.6))
    root.geometry(f"{w}x{round(w/1.6)}")
    root.minsize(800, 500)
    live = Stream()
    worker = threading.Thread(target=live.run, args=(connect,), daemon=True)
    dash = Dashboard(root, live)
    def close():
        live.closed.set()
        root.destroy()
    root.protocol("WM_DELETE_WINDOW", close)
    worker.start()
    dash.update()
    root.mainloop()
    worker.join(timeout=5)
