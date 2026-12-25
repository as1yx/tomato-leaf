import os,hashlib,ubinascii
def sha(p):
    h=hashlib.sha256()
    with open('/sdcard/'+p,'rb') as f:
        while True:
            data=f.read(4096)
            if not data:break
            h.update(data)
    return ubinascii.hexlify(h.digest())
print(os.listdir('/sdcard'))
print(sha('bad_main.py'),sha('boot.py'))
if sha('bad_main.py')==b'6f07c109557509a7db788de4ec49bebda9600a5f25784fc6831965bc62b1e9db' and 'main.py' not in os.listdir('/sdcard'):
    os.rename('/sdcard/bad_main.py','/sdcard/main.py')
    print('RESTORED',sha('main.py'))
print(os.listdir('/sdcard/tomato/logs'))
print(open('/sdcard/tomato/logs/predictions.csv').read()[:600])
