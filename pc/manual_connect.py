import time,serial,struct,sys,pathlib
from board_link import Board
def connect():
    end=time.monotonic()+180
    with Board('COM3') as b:
        if b.query(135,4)==bytes(4):return
        b.send(12)
        time.sleep(.6)
    print('waiting for reset',flush=True)
    while time.monotonic()<end:
        try:
            with serial.Serial('COM3',12000000,timeout=.08,write_timeout=.3) as s:
                while time.monotonic()<end:
                    s.write(struct.pack('<BBI',48,135,4))
                    d=s.read(4)
                    if d==bytes(4):
                        time.sleep(.65)
                        s.write(struct.pack('<BBI',48,135,4))
                        if s.read(4)==bytes(4):
                            print('idle',flush=True)
                            return
                    if d==b'\1\0\0\0':
                        s.write(struct.pack('<BBI',48,6,0))
                        time.sleep(.18)
        except (OSError,serial.SerialException):
            time.sleep(.025)
    raise TimeoutError
probe="""import os,sys
print(os.uname(),os.listdir('/sdcard'))
print(os.stat('/sdcard/main.py'))
print(os.statvfs('/sdcard'))
import hashlib,ubinascii
h=hashlib.sha256()
with open('/sdcard/main.py','rb') as f:
 while True:
  d=f.read(4096)
  if not d: break
  h.update(d)
print(ubinascii.hexlify(h.digest()))
"""
if __name__=='__main__':
    connect()
    with Board('COM3') as b:print(b.run(probe))
