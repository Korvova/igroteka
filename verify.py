"""Offline smoke test plus the regression for a sky-coloured box on the brick wall."""
from prepare import prepare,local
from nova import Renderer,read,np

def verify():
    prepare()
    r=Renderer(scale=4)
    wall=read(local/'t780.png')
    source=read(local/'t420.png')
    assert r.render(source).shape==(960,1024,3) and r.active and r.player
    r.render(wall)
    assert r.old_tiles.get((62,192))=='spike'
    assert (r.prev[161:176,111:126,2]==108).sum()==0
    # Move only the old sprite pixels over known brickwork to test all alignments.
    sprite=source[186:208,44:60]
    mask=np.isin(sprite[:,:,2],[66,92,255])
    assert mask.sum()>100
    for x in range(115,187):
        frame=wall.copy()
        frame[186:208,x:x+16][mask]=sprite[mask]
        r.render(frame)
        assert r.active and abs(r.player[0]-x-8)<=2
        assert np.array_equal(r.prev[186:208,x:x+16],wall[186:208,x:x+16]),x
    print('OK: ONNX, 1024 x 960, 72 wall positions')

if __name__=='__main__':verify()
