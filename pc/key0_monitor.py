import serial, time,sys
t=time.monotonic()
with open('results/key0_soak.txt','ab',buffering=0) as log:
    def out(d):
        log.write(d)
        print(d.decode('utf8','replace'),end='',flush=True)
    out(('\nMONITOR '+time.ctime()+'\n').encode())
    started=False
    last=t
    while time.monotonic()-t<2050:
        try:
            with serial.Serial('COM3',12000000,timeout=.3) as s:
                out(('\nCONNECTED '+time.ctime()+'\n').encode())
                while True:
                    d=s.read(4096)
                    if d:
                        out(d)
                        last=time.monotonic()
                        if b'TOMATO_' in d:started=True
                    if time.monotonic()-last>(42 if started else 160) or time.monotonic()-t>2050:
                        out(('\nMONITOR_END '+time.ctime()+'\n').encode())
                        sys.exit()
        except OSError as e:
            if started:
                out(('\nDISCONNECTED '+time.ctime()+repr(e)+'\n').encode())
                break
            time.sleep(.1)
