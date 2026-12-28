from nova import *
import time,av,json
from PIL import Image,ImageDraw,ImageFont
def show():
    engine=Renderer()
    rows=sorted((BASE/'local/game00').glob('*.png'))[6:306]
    assert len(rows)==300
    target=av.open(str(BASE/'nova_before_after.mp4'),'w')
    stream=target.add_stream('libx264',rate=30)
    stream.width=1088
    stream.height=576
    stream.pix_fmt='yuv420p'
    stream.options={'crf':'16','preset':'fast'}
    # Header of the split-screen game preview.
    header=Image.new('RGB',(1088,576),(14,24,36))
    draw=ImageDraw.Draw(header)
    font=ImageFont.truetype('segoeuib.ttf',24)
    draw.text((24,17),'Nova   /   NES',font=font,fill=(206,216,231))
    draw.text((552,17),'Nova HD   /   Лес',font=font,fill=(151,241,182))
    canvas=np.array(header)[:,:,::-1].copy()
    elapsed=[]
    phase_errors=0
    last=None
    lastframe=None
    jitter=[]
    for i,p in enumerate(rows):
        a=read(p)
        t=time.perf_counter()
        hd=engine.render(a)
        elapsed.append((time.perf_counter()-t)*1000)
        if last is not None:
            if engine.phase is not None and abs(engine.scroll-previous)>6:phase_errors+=1
            stable=cv2.erode((np.all(a==last,axis=2)).astype(np.uint8),np.ones((13,13),np.uint8))
            stable[:42,:34]=0
            stable=cv2.resize(stable,(512,480),interpolation=cv2.INTER_NEAREST)
            if stable.sum()>0 and engine.scroll==previous:
                jitter.append(np.mean(cv2.mean(cv2.absdiff(hd,lastframe),mask=stable)[:3]))
        last,lastframe,previous=a,hd,engine.scroll
        canvas[72:552,24:536]=cv2.resize(a,(512,480),interpolation=cv2.INTER_NEAREST)
        canvas[72:552,552:1064]=hd
        for pkt in stream.encode(av.VideoFrame.from_ndarray(canvas,format='bgr24')):target.mux(pkt)
    for pkt in stream.encode():target.mux(pkt)
    target.close()
    print(len(elapsed),np.percentile(elapsed,[50,95]),'large shifts',phase_errors,'static jitter',len(jitter),np.percentile(jitter,[50,95]))
    print('video frames',sum(1 for _ in av.open(str(BASE/'nova_before_after.mp4')).decode(video=0)))
if __name__=='__main__': show()
