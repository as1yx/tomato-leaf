from pc.board_link import Board
from pathlib import Path
import hashlib
p=Path('artifacts/key0_entry.py')
old=p.read_bytes()
assert hashlib.sha256(old).hexdigest()=='4164be762efe8149991821da43df795ee13a0a59fc8cbbe388024dba0ff4d423'
src=old.decode().replace('    time.sleep_ms(120)\n    return key.value() == 0','''    for _ in range(20):
        time.sleep_ms(50)
        if key.value() != 0:
            return False
    for _ in range(200):
        time.sleep_ms(50)
        if key.value() == 1:
            time.sleep_ms(80)
            return key.value() == 1
    return False''')
compile(src,'boot.py','exec')
Path('artifacts/key0_hold_release.py').write_bytes(src.encode())
with Board('COM3') as b:
    assert b.query(135,4)==bytes(4)
    check=Path('results/restore_factory_name.py').read_text().split('print(os.listdir')[0]
    result=b.run(check+"print(sha('main.py'),sha('boot.py'))\nprint(open('/sdcard/tomato/logs/timing.csv').read())\nprint(open('/sdcard/tomato/logs/predictions.csv').read())")
    Path('results/key0_before_restart.txt').write_text(result)
    assert '6f07c109557509a7db788de4ec49bebda9600a5f25784fc6831965bc62b1e9db' in result and hashlib.sha256(old).hexdigest() in result
    b.put('boot.py',src.encode(),1023)
    print(b.run(check+"print(sha('main.py'),sha('boot.py'))"))
    b.send(5,b'import machine,time\ntime.sleep_ms(500)\nmachine.reset()\n')
    import time
    time.sleep(1)
