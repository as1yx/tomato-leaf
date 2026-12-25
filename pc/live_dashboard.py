"""Responsive presentation view for the K230D BOX manual USB launcher."""
from collections import deque
import time
import tkinter as tk

from PIL import Image, ImageTk

BG = "#0a131b"
PANEL = "#12212d"
LINE = "#263b49"
FG = "#f1f6fa"
MUTED = "#a3b8c8"
GREEN, SKY, AMBER, RED = "#65e1b0", "#6bc7ff", "#ffc06b", "#ff8783"
LABELS = {"healthy": ("健康", GREEN, 0), "wilt": ("枯萎", AMBER, 1), "lesion": ("病变", RED, 2)}
STATUS = {"waiting": "等待稳定", "reframe": "请重新取景", "unavailable": "识别不可用",
          "unhealthy": "细分失败", "": "等待识别"}


def percent(p):
    return "—" if p is None else f"{100*p:.1f}%"


def fps_text(rate):
    return "—" if rate is None else f"{rate:.1f}"


class Dashboard:
    def __init__(self, root, live):
        self.root, self.live = root, live
        self.c = tk.Canvas(root, bg=BG, highlightthickness=0)
        self.c.pack(fill="both", expand=True)
        self.history = deque(maxlen=30)
        self.tick = self.previous = self.last_frame = self.last_ui = None
        self.rotation = 0
        self.image_id = self.c.create_image(0, 0)
        self.font = "Microsoft YaHei UI"
        def full(event):
            root.attributes("-fullscreen", not root.attributes("-fullscreen"))
        def rotate(event):
            self.rotation = (self.rotation + 90) % 360
        root.bind("<F11>", full)
        self.c.bind("<Double-Button-1>", full)
        root.bind("<Escape>", lambda e: root.attributes("-fullscreen", False))
        root.bind("r", rotate)
        root.bind("R", rotate)

    def xy(self, x, y):
        return round(self.ox + x*self.s), round(self.oy + y*self.s)

    def text(self, x, y, text, size=15, color=FG, bold=False, anchor="w", latin=False):
        family = "Segoe UI" if latin else self.font
        self.c.create_text(*self.xy(x,y), text=text, anchor=anchor, fill=color, tags="ui",
                           font=(family, -max(10,round(size*self.s)), "bold" if bold else "normal"))

    def line(self, a, b, color=LINE, width=1):
        self.c.create_line(*self.xy(*a), *self.xy(*b), fill=color,
                           width=max(1,round(width*self.s)), tags="ui")

    def box(self, x, y, w, h, color=PANEL, r=12):
        r = min(r, h/2, w/2)
        pts = [(x+r,y),(x+w-r,y),(x+w,y),(x+w,y+r),(x+w,y+h-r),(x+w,y+h),
               (x+w-r,y+h),(x+r,y+h),(x,y+h),(x,y+h-r),(x,y+r),(x,y)]
        self.c.create_polygon(*[self.xy(*p) for p in pts], smooth=True,
                              splinesteps=8, fill=color, tags="ui")

    def dot(self, x, y, color, r=4):
        self.c.create_oval(*self.xy(x-r,y-r), *self.xy(x+r,y+r), fill=color, outline="", tags="ui")

    def header(self, online, stopped):
        self.box(30,23,48,48,"#173a34",13)
        pts = [(42,57),(40,39),(67,33),(67,50),(57,62),(43,58)]
        self.c.create_polygon(*[self.xy(*p) for p in pts], smooth=True, fill=GREEN, tags="ui")
        self.line((40,62),(60,42),"#173a34",2)
        self.text(94,46,"番茄叶片健康识别",26,FG,True)
        self.line((328,34),(328,60))
        self.text(348,47,"K230D BOX    /    双模型推理",16,MUTED)
        self.text(1082,47,"直拍模式",16,MUTED,anchor="e")
        self.box(1106,28,144,38,"#173a34" if online else PANEL,18)
        self.dot(1128,47,GREEN if online else AMBER)
        self.text(1185,47,"USB 实时回传" if online else ("已断开" if stopped else "等待连接"),
                  15,GREEN if online else AMBER,True,"center")
        self.text(30,777,"KPU   /   UINT8     ·     摄像头 640 × 360     ·     直拍模式请将单片叶子放入框内",14,MUTED)
        self.text(1250,777,"F11  全屏       Esc  退出全屏       R  旋转",14,MUTED,anchor="e")

    def result(self, stats):
        label, values, stamp = stats[:3] if stats else ("", (None,)*3, "")
        title, color, index = LABELS.get(label, (STATUS.get(label,"等待识别"), MUTED, -1))
        self.box(850,94,400,450)
        self.text(875,126,"最近识别结果",18,FG,True)
        self.text(1225,126,stamp or "—",16,MUTED,anchor="e",latin=True)
        self.text(875,185,title,42 if index>=0 else 28,color,True)
        self.text(1225,181,percent(values[index]) if index>=0 else "—",38,color,True,"e",True)
        self.text(1225,219,"当前阶段置信度",14,MUTED,anchor="e")
        self.line((875,242),(1225,242))
        self.text(875,268,"01    健康初筛",15,MUTED,True)
        self.text(1225,268,"非健康  "+percent(1-values[0]) if values[0] is not None else "—",
                  14,MUTED,anchor="e")
        self.text(875,364,"02    异常细分",15,MUTED,True)
        state = "未调用" if label=="healthy" else "已调用" if values[1] is not None else "—"
        self.text(1225,364,state,14,MUTED,anchor="e")
        for i,(name,col,_) in enumerate(LABELS.values()):
            y = (303,398,466)[i]
            p = values[i]
            self.dot(880,y,col if p is not None else MUTED)
            self.text(896,y,name,18,FG if p is not None else MUTED,True)
            self.text(1225,y,percent(p),21,col if p is not None else MUTED,True,"e",True)
            self.box(875,y+20,350,7,LINE,4)
            if p:
                self.box(875,y+20,350*p,7,col,4)
        self.text(875,521,"枯萎和病变的分数仅在异常细分时计算",14,MUTED)

    def record(self, now, stats, fps):
        sec = int(now)
        if self.tick == sec:
            return
        counts = stats[4] if stats else None
        if self.tick is not None:
            if counts and self.previous and self.tick == sec-1:
                diff = tuple(max(0,a-b) for a,b in zip(counts,self.previous))
                self.history.append((stats[3],fps,*diff))
            else:
                self.history.extend([(None,)*4] * min(30,sec-self.tick))
        self.tick, self.previous = sec, counts

    def plot(self, x, w, series, limit):
        y, h = 653, 61
        for i in range(4):
            self.line((x,y+h*i/3),(x+w,y+h*i/3))
        for i in range(7):
            self.line((x+w*i/6,y),(x+w*i/6,y+h))
        for idx, color in series:
            prev = None
            for j,row in enumerate(self.history):
                v = row[idx]
                if v is None:
                    prev = None
                    continue
                px = x + (30-len(self.history)+j+.5)*w/30
                py = y+h-h*min(1,v/limit)
                if idx >= 2:
                    if v:
                        self.box(px-w/100,py,w/50,y+h-py,color,2)
                elif prev:
                    self.line(prev,(px,py),color,2)
                else:
                    self.dot(px,py,color,2)
                prev = px,py

    def performance(self, stats, fps):
        board, counts, costs = stats[3:] if stats else (None,(None,None),(None,None))
        self.box(30,564,480,188)
        self.text(52,593,"预览帧率",18,FG,True)
        self.text(488,593,"最近 30 秒",14,MUTED,anchor="e")
        for x,color,name,rate in ((57,GREEN,"板端",board),(277,SKY,"电脑",fps)):
            self.dot(x,628,color)
            self.text(x+14,628,name,16,MUTED)
            self.text(x+62,626,fps_text(rate)+" FPS",21,color,True,latin=True)
        self.plot(52,436,[(0,GREEN),(1,SKY)],12)
        self.text(52,733,"30 秒前",13,MUTED)
        self.text(270,733,"0 – 12 FPS",13,MUTED,anchor="center",latin=True)
        self.text(488,733,"现在",13,MUTED,anchor="e")
        for i,(name,color) in enumerate((("健康初筛",GREEN),("异常细分",SKY))):
            x = 530+i*370
            self.box(x,564,350,188)
            self.text(x+22,593,name,18,FG,True)
            self.text(x+328,593,"每秒调用  /  30 秒",14,MUTED,anchor="e")
            total = str(counts[i]) if counts[i] is not None else "—"
            self.text(x+22,626,"累计  "+total+"  次",18,color,True)
            self.text(x+328,627,"本轮跳过" if i and stats and stats[0]=="healthy"
                      else "已调用" if counts[i] else "待调用",15,MUTED,anchor="e")
            self.plot(x+22,306,[(2+i,color)],2)
            load, score = costs[i] or ("—","—")
            self.text(x+22,733,f"上次加载 {load} ms",14,MUTED)
            self.text(x+328,733,f"推理 {score} ms",14,MUTED,anchor="e")

    def update(self):
        if self.live.closed.is_set():
            return
        w,h = self.c.winfo_width(), self.c.winfo_height()
        if w<100 or h<100:
            self.root.after(30,self.update)
            return
        self.s = min(w/1280,h/800)
        self.ox,self.oy = (w-1280*self.s)/2,(h-800*self.s)/2
        frame, now = self.live.frame, time.monotonic()
        stale = frame is not None and now-frame[1]>3
        online = frame is not None and not self.live.ended and not stale
        fps, stats = frame[2:] if online else (None,None)
        self.record(now,stats,fps)
        if online:
            key = frame[1],w,h,self.rotation
            if key != self.last_frame:
                image = frame[0]
                # Remove the two LCD text bands. The camera and its complete ROI stay visible.
                if image.size == (640,480):
                    image = image.crop((0,64,640,424))
                if self.rotation:
                    image = image.rotate(self.rotation,expand=True)
                factor = self.s * min(800/image.width,450/image.height)
                size = round(image.width*factor),round(image.height*factor)
                self.photo = ImageTk.PhotoImage(image.resize(size,Image.Resampling.BILINEAR))
                self.c.coords(self.image_id,*self.xy(430,319))
                self.c.itemconfigure(self.image_id,image=self.photo,state="normal")
                self.last_frame = key
        else:
            self.c.itemconfigure(self.image_id,state="hidden")
            self.last_frame = None
        # Refresh labels independently of the camera. No per-frame backlog.
        msg = "等待新画面" if stale and not self.live.ended else self.live.status
        key = (w,h,online,msg,self.tick,stats[:3] if stats else None, self.live.ended)
        if key != self.last_ui:
            self.last_ui = key
            self.c.delete("ui")
            self.header(online,self.live.ended)
            if not online:
                self.box(30,94,800,450,"#0f1e28")
                for x,dx in ((66,1),(794,-1)):
                    for y,dy in ((130,1),(508,-1)):
                        self.line((x,y),(x+dx*30,y),LINE,3)
                        self.line((x,y),(x,y+dy*30),LINE,3)
                self.text(430,290,msg,22,GREEN,True,"center")
                if not self.live.ended:
                    self.text(430,340,"请保持 CanMV IDE 和其他串口工具关闭",16,MUTED,anchor="center")
            self.result(stats)
            self.performance(stats,fps)
        self.root.after(28,self.update)
