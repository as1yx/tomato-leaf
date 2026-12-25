"""Read-only analysis of PC backups. Does not access the K230D or run any firmware."""
from pathlib import Path
import ast, re, json, zipfile, hashlib
root=Path(__file__).resolve().parents[1]
r=root/'results'
d=r/'factory_restore_20261222'
src=(d/'main.py.bak').read_bytes()
assert hashlib.sha256(src).hexdigest() in (d/'verify.txt').read_text(encoding='utf8')
tree=ast.parse(src)
block=next(n for n in tree.body if isinstance(n,ast.If) and '__main__' in ast.unparse(n.test))
values={ast.unparse(n.targets[0]):ast.literal_eval(n.value) for n in block.body if isinstance(n,ast.Assign) and isinstance(n.value,(ast.List,ast.Constant))}
loop=next(n for n in ast.walk(block) if isinstance(n,ast.While))
call_lines={ast.unparse(n.func):n.lineno for n in ast.walk(block) if isinstance(n,ast.Call)}
assert not any(isinstance(n,ast.Call) and ast.unparse(n.func)=='open' for n in ast.walk(loop) if isinstance(n,ast.Call) and n.lineno<call_lines['button0.is_pressing'])
assert values['anchor_len'] * values['det_dim'] * 4 == 67200
assert 'prior_data_320.bin 67200' in (d/'verify.txt').read_text()
with zipfile.ZipFile(root/'data/compiler/canmv-v1.3.zip') as z:
 def get(name):return z.read(next(p for p in z.namelist() if p.endswith(name))).decode()
 sensor=get('media/sensor.py')
 display=get('media/display.py')
 pipe=get('libs/PipeLine.py')
 assert 'PIXEL_FORMAT_RGB_888_PLANAR' in pipe and 'PIXEL_FORMAT_YUV_SEMIPLANAR_420' in pipe
 assert 'pixel' in sensor and 'out_width * out_height * 3' in sensor
 assert 'if pix_format == Sensor.RGB565:' in sensor and 'pix_format = PIXEL_FORMAT_RGB_888' in sensor
 num=int(re.search(r'_dft_output_buff_num = (\d+)',sensor)[1])
 assert 'Display.ST7701' in pipe and 'to_ide=True' in pipe and 'blk_cnt = 4' in display
 assert 'blk_cnt = cls._osd_layer_num + 2' in display
def page(n):return (n+4095)//4096*4096
def budget(w,h,dual):
 raw=w*h*3
 rgb=page(raw)*num
 yuv=page(640*480*3//2)*num if dual else 0
 back=640*480*2*4 if dual else 0
 osd=640*480*4*3
 return dict(frame_bytes=raw,rgb_pool=rgb,yuv_pool=yuv,ide_pool=back,display_pool=osd,subtotal_mib=round((rgb+yuv+back+osd)/2**20,3))
pools={'face_backup':budget(*values['rgb888p_size'],True),'face_vendor_web':budget(640,360,True),'tomato_r2':budget(640,480,False)}
timing={}
for name in ['board_baseline_raw','board_baseline_probe']:
 s=(r/(name+'.txt')).read_text(encoding='utf8',errors='replace')
 frames=re.findall(r'PROBE (\d+) (\d+) (capture begin|capture end|analysis end|show end|log begin|log end)',s)
 timing[name]=dict(last=frames[-1],since_first_capture_ms=int(frames[-1][1])-int(frames[0][1]),last_completed=next(f for f in reversed(frames) if f[2]=='show end'))
facts=dict(face_control_flow=call_lines, camera_buffers_per_channel_assumed=num,
           estimated_selected_pools=pools,probe=timing)
print(json.dumps(facts,indent=1))
out=r/'face_diagnosis'
out.mkdir(exist_ok=True)
(out/'evidence.json').write_text(json.dumps(facts,indent=2),encoding='utf8')

