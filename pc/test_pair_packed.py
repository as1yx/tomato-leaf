"""Exercise the manual CanMV adapter against virtual media, fake KPU and forbidden writes."""
import importlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
from types import SimpleNamespace as NS
from unittest.mock import patch
import weakref

import numpy as np
from .guarded_sim import Clock, OUT, SOURCES


def main():
    clock = Clock()
    sequence = [0]*8 + ([1]*28+[0]*6) + ([2]*28+[0]*6) + ([3]*28+[0]*6)
    shown, scores, closed, titles = [], [], [], []
    state = NS(i=0, tensor=None, last=None, inputs=0, pool=0)

    class Camera:
        VGA = RGB565 = 1

        def __init__(self, **kwargs): pass
        def reset(self): pass
        def set_framesize(self, x): pass
        def set_pixformat(self, x): pass
        def _set_chn_fps(self, fps): pass
        def run(self): pass
        def stop(self): closed.append('sensor')

        def snapshot(self, timeout):
            if state.i >= len(sequence):
                raise KeyboardInterrupt
            state.i += 1
            return NS(copy_to=lambda frame: setattr(frame, 'pix', sequence[state.i-1]))

    class Frame:
        def __init__(self, w, h, fmt):
            self.buf = np.zeros((h,w,3), dtype=np.uint8)
        def bytearray(self): return self.buf
        def to_numpy_ref(self): return self.buf
        def to_rgb888(self, roi, alloc, data): data[:] = self.pix
        def draw_rectangle(self, *a, **kw): pass
        def draw_string_advanced(self, x, y, size, text, **kw):
            if y == 3:
                titles.append(text)

    class Meter:
        def measure(self, frame):
            return dict(status='ok' if frame.pix else 'too_small',
                        leaf_px=35000, green_px=17500, green_pct=50 if frame.pix else None)

    class Resize:
        def set_dtype(self,*args): pass
        def set_resize_param(self,*args): pass
        def build(self, a, b):
            assert a==[1,3,368,368] and b==[1,3,224,224]
            return self
        def run(self, src, dst):
            state.inputs += 1
            dst[:] = src[:,:,:224,:224]  # uniform synthetic frame
            state.tensor = None

    class KPU:
        def __init__(self):
            assert state.last is None or state.last() is None
            state.last = weakref.ref(self)
        def inputs_size(self): return 1
        def outputs_size(self): return 1
        def load_kmodel(self, name):
            self.stage = 1 if name.endswith('_health.kmodel') else 2
        def set_input_tensor(self, index, tensor):
            assert tensor.shape == (1,3,224,224)
            if self.stage == 1:
                state.tensor = tensor
            else:
                assert state.tensor is tensor
            self.pix = int(tensor[0,0,0,0])
            assert self.pix == sequence[state.i-1] and self.pix > 0
        def run(self):
            scores.append((state.i,self.stage))
        def get_output_tensor(self, index):
            positive = self.pix > 1 if self.stage==1 else self.pix == 3
            arr = np.array([0., 3. if positive else -3.])
            return NS(to_numpy=lambda:arr)

    def clear_pool():
        assert state.last is None or state.last() is None
        state.tensor = None
        state.pool += 1

    def media(name):
        return NS(init=lambda *a,**kw:None, deinit=lambda:closed.append(name),
                  ST7701=1, show_image=lambda frame:shown.append(frame.pix))

    mock = {'image':NS(Image=Frame,RGB565=1,RGB888=2,ALLOC_REF=0),
            'media':NS(), 'media.sensor':NS(Sensor=Camera),
            'media.display':NS(Display=media('display')), 'media.media':NS(MediaManager=media('media')),
            'nncase_runtime':NS(kpu=KPU, from_numpy=lambda x:x, ai2d=Resize,
                                ai2d_format=NS(NCHW_FMT=0),interp_method=NS(tf_bilinear=0),
                                interp_mode=NS(half_pixel=0),shrink_memory_pool=clear_pool),
            'ulab': NS(numpy=np)}
    with tempfile.TemporaryDirectory() as directory, patch.dict(sys.modules,mock):
        from .pair_nolog_pack import make
        files = make()
        rt = NS()
        src = next(data for n,data in files.items() if n.endswith('.py') and not n.endswith('manual.py'))
        exec(compile(src,'manual_bundle','exec'), vars(rt))
        rt.GreenMeter = Meter
        rt.time = clock
        rt.os = NS(EXITPOINT_ENABLE=1, EXITPOINT_ENABLE_SLEEP=2,exitpoint=lambda *a:None,stat=os.stat)
        for path, folder in zip(rt.MODELS, SOURCES):
            dest = Path(directory) / path
            dest.write_bytes(files[path])
        before = {p.relative_to(directory):p.stat().st_mtime_ns for p in Path(directory).rglob('*')}
        with patch('builtins.open', side_effect=AssertionError('unexpected file open')):
            rt.run(directory)
        assert before == {p.relative_to(directory):p.stat().st_mtime_ns for p in Path(directory).rglob('*')}
    assert closed == ['sensor','display','media']
    assert state.pool == 3 and shown == sequence
    assert len(titles) == len(sequence) and any(t.startswith('上次') for t in titles)
    assert all(t=='请重新取景' for t,pix in zip(titles,sequence) if not pix)
    assert all(s == 1 or sequence[i-1] in (2,3) for i,s in scores)
    assert state.inputs == sum(s==1 for _,s in scores)
    doc = dict(displayed=len(shown),preprocessed=state.inputs,stage2=len(scores)-state.inputs,
               pools_released=state.pool,cleanup=closed,writes=0)
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/'packed_adapter.json').write_text(json.dumps(doc,indent=2))
    print('PASS simulated media + KPU + no writes',len(shown))


if __name__ == '__main__':
    main()

