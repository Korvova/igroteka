from pathlib import Path
import struct,sys,hashlib
import cv2, numpy as np
home=Path(__file__).resolve().parent
local=home/'local'

def frames():
    with (local/'frames.dat').open('rb') as f:
        while h:=f.read(4):
            yield struct.unpack('<I',h)[0],np.frombuffer(f.read(240*256*3),np.uint8).reshape(240,256,3)

def collect(i,reference=False):
    from prepare import execute
    script=(home/'run.lua').read_text().replace('local run = 0',f'local run = {i}')
    if reference:
        script=script.replace('n>=590 and n%2==0','n==420 or n==720 or n==780 or n==900 or n==1080 or n==1600')
        script=script.replace('jump<cycle*0.72','jump<30').replace('local back=t>395','local back=false and t>395')
    execute(script,local/'frames.dat')
    if reference:
        for n,a in frames():
            (local/f't{n}.png').write_bytes(cv2.imencode('.png',a)[1])
        return
    folder=local/f'game{i:02d}'
    folder.mkdir(exist_ok=True)
    for n,a in frames():
        (folder/f'{n:04d}.png').write_bytes(cv2.imencode('.png',a)[1])
    print(i,len(list(folder.glob('*.png'))),flush=True)

if __name__=='__main__':
    for i in range(*map(int,sys.argv[1:])): collect(i)
    print('unique',len({hashlib.blake2s(p.read_bytes()).digest() for p in local.glob('game*/*.png')}))
