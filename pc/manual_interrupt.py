import time,serial,struct
from board_link import Board
t=time.monotonic()
with Board('COM3') as b:
    print('initial',b.query(135,4))
    b.send(12)
    while time.monotonic()-t<120:
        try:
            b.serial.write(b'\x03')
            time.sleep(.1)
            if b.serial.in_waiting:
                print(b.serial.read_all()[-120:])
        except OSError:break
print('lost',time.monotonic()-t)
while time.monotonic()-t<150:
    try:
        with serial.Serial('COM3',12000000,timeout=.012,write_timeout=.3) as s:
            print('connected',time.monotonic()-t)
            end=time.monotonic()+7
            while time.monotonic()<end:
                s.write(b'\x03')
                d=s.read(256)
                if d:print(d[-100:])
                if b'>>>' in d:break
            break
    except OSError:time.sleep(.01)
with Board('COM3') as b:
    print('final',b.query(135,4))
    if b.query(135,4)==bytes(4):
        from manual_connect import probe
        print(b.run(probe))
