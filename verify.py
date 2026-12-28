"""Offline smoke test plus the regression for a sky-coloured box on the brick wall."""
from prepare import prepare,local
from nova import Renderer,read,np,marten_pose

def verify():
    prepare()
    r=Renderer(scale=4)
    wall=read(local/'t780.png')
    source=read(local/'t420.png')
    assert r.render(source).shape==(960,1024,3) and r.active and r.player
    r.render(wall)
    assert r.old_tiles.get((62,192))=='spike'
    assert (r.prev[161:176,111:126,2]==108).sum()==0
    # Compressed row profiles for a normal step and both upside-down kicks.
    # Mirroring reverses the direction, not the animation phase.
    for sprite,rows in [
        (16,[4,6,6,7,9,9,9,9,13,11,12,10,8,7,6]),
        (18,[4,2,6,9,10,12,11,13,9,9,9,9,7,6,6]),
        (19,[6,7,8,10,12,11,13,9,9,9,9,7,6,6]),
        (16,[4,6,6,7,9,9,9,9,7,5,5,4,3,3,4]),
    ]:
        body=np.where(np.arange(15)<np.array(rows)[:,None],108,192)
        assert marten_pose(body)==(sprite,False)
        assert marten_pose(body[:,::-1])==(sprite,True)
    assert not np.array_equal(r.smooth_sprite(18,80,56,False)[0],r.smooth_sprite(19,80,56,False)[0])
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
