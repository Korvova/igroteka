"""Build a small tile dictionary from frames of the local game."""
from pathlib import Path
import cv2,numpy as np
from capture import local,home

def build():
    refs={}
    def frame(i):
        file=local/f't{i}.png'
        return cv2.imdecode(np.frombuffer(file.read_bytes(),np.uint8),1)[:,:,2]
    def add(key,p,x,y):
        refs[key]=frame(p)[y:y+16,x:x+16]
    for name,x,y in [('sky',96,64),('top',32,208),('soil',32,224),('leaf',48,16),
                     ('trunk',64,80),('bag',32,96),('sign',176,160),('sand',160,176),('sandy',160,192),
                     ('flower',160,160),('wood',32,112),('woodend',48,112)]:
        add(name,420,x,y)
    for name,x,y in [('trunk2',32,144),('trunk3',16,144),('bush',48,192),
                     ('button',160,160),('box',176,112),('join',112,96),('cap',16,128),('cap2',32,128)]:
        add(name,900,x,y)
    for name,x,y in [('brick',94,96),('paw',110,96),('spike',206,192),('palm',174,80),('thin',174,112)]:
        add(name,720,x,y)
    add('red',780,142,192)
    add('bridge',1080,88,128)
    # Unsupported ladder/door tiles use the learned layer directly.
    assert (refs['bag']==153).sum()==67 and (refs['box']==79).sum()==112, 'Несовместимая сцена. Проверьте версии ROM и Mesen.'
    add('edge',900,176,144)
    add('ledge',900,128,176)
    add('wall',900,160,192)
    np.savez_compressed(home/'patterns.npz',**refs)
if __name__=='__main__': build()
