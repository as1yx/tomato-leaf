import time,os
from machine import FPIOA, Pin
mux=FPIOA()
mux.set_function(34,mux.GPIO0+34)
k=Pin(34,Pin.IN,pull=Pin.PULL_UP,drive=7)
for i in range(8):
 print('KEY0', k.value())
 time.sleep_ms(100)
print(open('/sdcard/tomato/logs/timing.csv').read()[:1300])
print(os.listdir('/sdcard'))
