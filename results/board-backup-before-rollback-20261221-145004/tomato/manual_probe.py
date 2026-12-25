
import gc,sys,time,os
sys.path.insert(0, '/sdcard/tomato')
import app, static_check, self_test
s=time.ticks_ms()
print('TOMATO_BOOT_TICK',s)
self_test.run()
assert all(row['labels_match'] for row in static_check.run())
gc.collect()
started=time.ticks_ms()
n=0
n_ok=0
last=0
base=app.Sensor
app.Logger.sample=lambda *args: None
app.Logger.timing=lambda *args: None
class Camera:
    VGA=base.VGA
    RGB565=base.RGB565
    def __init__(self,**kw): self.sensor=base(**kw)
    def __getattr__(self,name): return getattr(self.sensor,name)
    def snapshot(self,**kw):
        global n
        if time.ticks_diff(time.ticks_ms(),started)>=65000: raise KeyboardInterrupt
        frame=self.sensor.snapshot(**kw)
        n+=1
        if n%2==0:
            frame.draw_rectangle(136,64,368,368,color=(39,78,184),fill=True)
            frame.draw_rectangle(205,119,190,220,color=(40,140,56),fill=True)
        return frame
app.Sensor=Camera
render=app.render
def draw(frame,metrics,health,log_failed):
    global last,n_ok
    if health['status']=='ok': n_ok+=1
    render(frame,metrics,health,log_failed)
    cur=time.ticks_diff(time.ticks_ms(),started)//1000
    if cur>=last+5:
        last=cur
        print('TOMATO_PROGRESS',cur,n,n_ok,gc.mem_free(),time.ticks_ms())
app.render=draw
app.run()
print('TOMATO_ISOLATION_DONE',time.ticks_diff(time.ticks_ms(),started),n,n_ok,time.ticks_ms())
