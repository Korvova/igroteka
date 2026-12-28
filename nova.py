"""Nova HD. Local two-frame ONNX shader and sprite renderer."""
import cv2, numpy as np, onnxruntime as ort
from pathlib import Path
from functools import lru_cache
cv2.setNumThreads(1)
BASE=Path(__file__).resolve().parent

def read(path):
    return cv2.imdecode(np.frombuffer(Path(path).read_bytes(),np.uint8),-1)

# Texture coordinates on the 1254 x 1254 transparent game atlas.
UV=[(25,28,302,288),(348,54,573,282),(650,67,904,278),(991,46,1199,284),
    (12,328,311,603),(341,333,616,603),(681,363,886,603),(1051,342,1144,602),
    (34,731,280,902),(320,709,617,838),(635,737,934,846),(994,655,1204,905),
    (42,974,272,1207),(341,965,605,1212),(664,1041,904,1161),(977,979,1210,1202)]
def marten_pose(body):
    """Decode Nova's pose directly from the visible rows, including paused frames."""
    mask=(body==108)|(body==181)|(body==254)
    rows=mask.sum(axis=1)
    # Upright, the body widens below the ears. On its back the widest
    # rows move above the middle and the two foot positions alternate.
    toe_highlight=np.any(body[1]==254) and not np.any(body[2]==254)
    feet_up=(rows[3:7].sum()>rows[-7:-3].sum()+3 and
             rows[3:7].sum()>=30 and (toe_highlight or rows[-1]>=5))
    if feet_up:
        sprite=18 if rows[1]<=3 else 19
        face=mask[-5:]
    else:
        sprite=16
        face=mask[:6]
    xs=np.nonzero(face)[1]
    return sprite, bool(len(xs) and xs.mean()>(mask.shape[1]-1)/2)

class Renderer:
    def __init__(self,threads=4,scale=2):
        if scale not in (2,3,4):raise ValueError('scale = 2, 3 or 4')
        self.scale=scale
        self.size=(256*scale,240*scale)
        opt=ort.SessionOptions()
        opt.intra_op_num_threads=threads
        self.net=ort.InferenceSession(str(BASE/'lite.onnx'),opt,providers=['CPUExecutionProvider'])
        self.bg=cv2.resize(read(BASE/'mountains.png')[:,:,:3],(480*scale,240*scale),interpolation=cv2.INTER_LANCZOS4)
        self.atlas=read(BASE/'atlas.png')
        self.marten=read(BASE/'marten.png')
        self.marten_hit=read(BASE/'marten_hit.png')
        self.spikes=read(BASE/'spikes.png')
        with np.load(BASE/'patterns.npz') as db:
            self.names=list(db)
            # Give each palette index an approximately equal distance in Hamming space.
            self.lut=np.full(256,15,np.uint8)
            self.lut[[192,12,92,153,234,247,79,184,255,66,181,108,254]]=[0,170,85,51,204,240,102,153,195,60,90,165,105]
            self.templates=self.lut[np.stack(list(db.values()))].reshape(-1,256)
            self.refs=np.stack(list(db.values()))
        self.palette=np.zeros((256,3),np.uint8)
        for b,g,r in [(255,223,192),(0,147,12),(48,228,92),(0,78,153),(34,158,234),
                      (165,216,247),(79,79,79),(184,184,184),(255,254,255),(255,64,66),
                      (32,49,181),(0,6,108),(112,129,254)]:
            self.palette[r]=b,g,r
        self.prev=None
        self.facing=False
        self.scroll=0
        self.phase=None
        self.old_tiles={}
        self.last_martens=[]
        self.player=None
        self.frame=0
        self.input=np.empty((1,6,240,256),np.float32)
        self.active=False

    @lru_cache(maxsize=320)
    def texture(self,id,w,h,flip):
        l,t,r,b=UV[id]
        img=cv2.resize(self.atlas[t:b,l:r],(w,h),interpolation=cv2.INTER_AREA)
        if flip: img=cv2.flip(img,1)
        return img[:,:,:3].copy(),cv2.threshold(img[:,:,3],110,255,cv2.THRESH_BINARY)[1]

    @lru_cache(maxsize=128)
    def smooth_sprite(self,id,w,h,flip):
        # Pre-multiply before reducing from the full-resolution atlas. Keeping
        # fractional coverage prevents jagged edges and dark transparent fringes.
        if id in (18,19):
            start=(id-18)*887
            src=self.marten_hit[244:712,start+8:start+878].astype(np.float32)
        elif id==17:
            src=self.spikes[91:1181,65:1189].astype(np.float32)
        elif id==16:
            small=cv2.resize(self.marten,(256,256),interpolation=cv2.INTER_AREA)
            src=small[12:244,7:255].astype(np.float32)
        else:
            l,t,r,b=UV[id]
            src=self.atlas[t:b,l:r].astype(np.float32)
        src[:,:,3]*=1/255
        src[:,:,:3]*=src[:,:,3:]
        img=cv2.resize(src,(w,h),interpolation=cv2.INTER_AREA)
        if flip: img=cv2.flip(img,1)
        return img[:,:,:3].copy(),np.repeat(1-img[:,:,3:],3,axis=2)

    def put(self,id,x,y,w,h,flip=False):
        s=self.scale
        x,y,w,h=int(x*s),int(y*s),int(w*s),int(h*s)
        l,t,r,b=max(0,x),max(0,y),min(self.size[0],x+w),min(self.size[1],y+h)
        if l>=r or t>=b:return
        cut=np.s_[t-y:b-y,l-x:r-x]
        dst=self.screen[t:b,l:r]
        if id in (0,1,2,3,11,12,13,14,15,16,17,18,19):
            premul,inv=self.smooth_sprite(id,w,h,flip)
            blended=cv2.multiply(dst,inv[cut],dtype=cv2.CV_32F)
            cv2.add(blended,premul[cut],dst,dtype=cv2.CV_8U)
        else:
            color,mask=self.texture(id,w,h,flip)
            cv2.copyTo(color[cut],mask[cut],dst)

    def identify(self,c):
        # Evaluate every possible horizontal alignment. A moving camera need not
        # be aligned with the 16 px NES grid.
        raw=cv2.LUT(c,self.lut)
        tiles=np.lib.stride_tricks.sliding_window_view(raw,(16,16))[::16]
        # Vote with a sparse sample before classifying the aligned cells.
        d,index=cv2.batchDistance(np.ascontiguousarray(tiles[:,:,::2,::4]).reshape(-1,32),
                                   self.templates.reshape(-1,16,16)[:,::2,::4].reshape(-1,32).copy(),
                                   cv2.CV_32S,normType=cv2.NORM_HAMMING,K=1)
        d=d.reshape(15,241)
        index=index.reshape(15,241)
        votes=np.where(index==0,0,np.maximum(0,12-d))
        score=votes.sum(0)
        phases=np.bincount(np.arange(241)%16,weights=score)
        shift=int(phases.argmax())
        d,index=cv2.batchDistance(np.ascontiguousarray(tiles[:,shift::16]).reshape(-1,256),self.templates,
                                   cv2.CV_32S,normType=cv2.NORM_HAMMING,K=1)
        d=d.reshape(15,-1)
        index=index.reshape(15,-1)
        # Pad a partially visible tile at either edge. Use only its visible pixels.
        left=shift-16 if shift else 0
        out={}
        for x in range(left,256,16):
            if 0<=x<=240:
                keys=index[:,x//16]
                dist=d[:,x//16]
            else:
                lo=max(0,-x)
                hi=min(16,256-x)
                part=raw[:,x+lo:x+hi].reshape(15,-1).copy()
                ref=self.templates.reshape(-1,16,16)[:,:,lo:hi].reshape(len(self.names),-1).copy()
                ds,ids=cv2.batchDistance(part,ref,cv2.CV_32S,normType=cv2.NORM_HAMMING,K=1)
                keys=ids.ravel()
                dist=ds.ravel()*16//(hi-lo)
            for j,(k,err) in enumerate(zip(keys,dist)):
                if k and err<245:
                    kind=self.names[k]
                    if kind=='bag' and err>105:continue
                    out[x,16*j]=kind
        if self.phase is not None:
            delta=(self.phase-shift+8)%16-8
            if delta or (self.prev is not None and len(out)!=len(self.old_tiles)):
                def score(dx):
                    return sum(1 for (x,y),kind in out.items() if self.old_tiles.get((x+dx,y))==kind)-.08*abs(dx)
                delta=max((delta,delta+16,delta-16),key=score)
            self.scroll+=delta
        self.old_tiles=out
        self.phase=shift
        return out

    def restore_under_sprite(self,frame,c,tiles,box,colors):
        # Reconstruct only covered sprite pixels using the still visible portion
        # of each background tile. Never clear the bounding rectangle to sky.
        x,y,w,h=box
        start=x-(x-self.phase)%16
        for ty in range(y-y%16,y+h,16):
            for tx in range(start,x+w,16):
                l,r=max(0,tx),min(256,tx+16)
                block=c[ty:ty+16,l:r]
                area=np.zeros_like(block,bool)
                area[max(0,y-ty):y+h-ty,max(0,x-l):x+w-l]=True
                covered=area & np.isin(block,colors)
                if not covered.any():continue
                refs=self.refs[:,:,l-tx:r-tx]
                good=~covered
                matches=((refs==block)&good).sum(axis=(1,2))
                best=int(matches.argmax())
                if matches[best]>=max(8,good.sum()*.72):
                    kind=self.names[best]
                    if kind!='sky':tiles[tx,ty]=kind
                    else:tiles.pop((tx,ty),None)
                    block[covered]=refs[best][covered]
                elif good.any():
                    # Unknown tiles keep their predominant local colour.
                    block[covered]=np.bincount(block[good]).argmax()
                else:continue
                frame[ty:ty+16,l:r][covered]=self.palette[block[covered]]

    def render(self,a):
        c=np.ascontiguousarray(a[:,:,2])
        self.active=(np.count_nonzero(c==192)>3500 and np.count_nonzero(c==247)>800 and
                     np.count_nonzero(c==12)>350 and np.count_nonzero(c==234)>30)
        if not self.active:
            self.prev=self.phase=self.player=None
            self.last_martens=[]
            self.scroll=0
            return cv2.resize(a,self.size,interpolation=cv2.INTER_NEAREST)
        self.frame+=1
        a=a.copy()
        tiles=self.identify(c)
        blue=(c==66).astype(np.uint8)
        blue[:41,:33]=0
        stats=cv2.connectedComponentsWithStats(cv2.dilate(blue,np.ones((3,3),np.uint8)))[2][1:]
        hero=None
        for x,y,w,h,n in stats.tolist():
            if 12<=h<=30 and 9<=w<=26 and n>85:
                hero=(x+1,y+1,w-2,h-2)
                self.restore_under_sprite(a,c,tiles,hero,(66,92,255))
                break
        # The wall and walking enemy share two colours. Exclude the solid
        # blocks, then use the dark outline and bright moving highlights.
        rust=((c==108)|(c==181)|(c==254)).astype(np.uint8)
        for (tx,ty),kind in tiles.items():
            if kind=='red':rust[ty:ty+16,max(0,tx):tx+16]=0
        martens=[]
        for x,y,w,h,n in cv2.connectedComponentsWithStats(rust)[2][1:].tolist():
            if not (8<=w<=17 and 12<=h<=17 and 60<=n<=175):continue
            body=c[y:y+h,x:x+w]
            if (body==108).sum()<18 or (body==254).sum()<5:continue
            sprite,flip=marten_pose(body)
            martens.append((x+w//2,y+h,sprite,flip))
            self.restore_under_sprite(a,c,tiles,(x,y,w,h),(108,181,254))
        # A hit can hide most of the enemy behind Nova. Reuse the most
        # recent pose only when the remaining sprite colours are still there.
        if hero:
            hx,hy,hw,hh=hero
            for world,py,sprite,flip in self.last_martens:
                px=world-self.scroll
                if not (hx-7<=px<hx+hw+7 and hy<py and hy+hh>py-15):continue
                if any(abs(x-px)<14 and abs(y-py)<10 for x,y,_,_ in martens):continue
                left,right=max(0,px-7),min(256,px+8)
                top=max(0,py-15)
                patch=c[top:py,left:right]
                if (patch==108).sum()<7 or (patch==254).sum()<2:continue
                if not 14<=rust[top:py,left:right].sum()<=130:continue
                martens.append((px,py,sprite,flip))
                self.restore_under_sprite(a,c,tiles,(left,top,right-left,py-top),(108,181,254))
        self.last_martens=[(x+self.scroll,y,s,f) for x,y,s,f in martens]
        fire=(c==181).astype(np.uint8)
        fires=[]
        for x,y,w,h,n in cv2.connectedComponentsWithStats(fire)[2][1:].tolist():
            if 7<=w<=17 and 7<=h<=20 and n>18 and np.any(c[y:y+h,x:x+w]==234) and not np.any(c[y:y+h,x:x+w]==108):
                fires.append((x,y,w,h))
                self.restore_under_sprite(a,c,tiles,fires[-1],(181,234,247))
        last=self.prev if self.prev is not None else a
        self.prev=a
        np.multiply(a.transpose(2,0,1),1/255.,out=self.input[0,:3],dtype=np.float32)
        np.multiply(last.transpose(2,0,1),1/255.,out=self.input[0,3:],dtype=np.float32)
        pred=self.net.run(None,{'input':self.input})[0][0]
        color=cv2.convertScaleAbs(cv2.merge(pred[:3]),alpha=255)
        alpha=np.clip(pred[3],0,1)
        s=self.scale
        off=int(s*(95+90*np.sin(self.scroll/750)))
        bg=self.bg[:,off:off+self.size[0]]
        # Learned material color + antialiasing on the original layer.
        # Keep unsupported graphics, moving hazards and the HUD visible.
        mask=(c!=192).astype(np.uint8)
        erase=np.zeros_like(mask)
        groups={}
        # Clouds are background. A cloud's outline uses grey, never player blue.
        for x,y,w,h,n in cv2.connectedComponentsWithStats(((c==255)|(c==79)|(c==184)).astype(np.uint8))[2][1:].tolist():
            if 4<=w<=42 and h<=16 and y<96 and n>40 and np.any(c[y:y+h,x:x+w]==255):
                area=erase[y:y+h,x:x+w]
                a0=c[y:y+h,x:x+w]
                area[(a0==255)|(a0==79)|(a0==184)]=1
        for (x,y),k in tiles.items():
            groups.setdefault(k,[]).append((x,y))
            if k in ('top','ledge','soil','edge','wall','sand','sandy','brick','paw','box','red','ladder','bridge','flower','door'):continue
            erase[y:y+16,max(0,x):x+16]=1
            if k in ('bush','cap','cap2'):erase[y-8:y,max(0,x):x+16]=1
        mask[erase>0]=0
        coverage=cv2.resize(mask*255,(512,480),interpolation=cv2.INTER_LINEAR)
        coverage=cv2.addWeighted(coverage,.8,cv2.convertScaleAbs(alpha,alpha=255),.2,0)
        coverage[cv2.resize(erase,(512,480),interpolation=cv2.INTER_NEAREST)>0]=0
        self.screen=bg.copy()
        fg=cv2.threshold(coverage,127,255,cv2.THRESH_BINARY)[1]
        if s!=2:
            color=cv2.resize(color,self.size,interpolation=cv2.INTER_LINEAR)
            fg=cv2.resize(fg,self.size,interpolation=cv2.INTER_NEAREST)
        cv2.copyTo(color,fg,self.screen)
        # The screen map is authoritative. No synthesized collision geometry.
        for k in ('trunk','trunk2','trunk3','thin'):
            for x,y in groups.get(k,[]):
                self.put(7,x+{'trunk':0,'trunk2':0,'trunk3':12,'thin':8}[k],y,16 if k=='trunk' else (8 if k=='thin' else 4),16)
        for k in ('cap','cap2','bush','palm'):
            for x,y in groups.get(k,[]):
                if k=='cap':self.put(5,x-1,y-9,34,26)
                elif k=='cap2' and tiles.get((x-16,y))!='cap':self.put(5,x-17,y-9,34,26)
                elif k=='bush':self.put(6,x-1,y-7,18,24)
                elif k=='palm':self.put(5,x,y-1,24,18)
        # Merge leafy blocks into crowns and adjacent branch tiles into planks.
        leaves=groups.get('leaf',[])
        for tx in sorted({x for x,y in groups.get('trunk',[])}):
            bottom=min(y for x,y in groups['trunk'] if x==tx)
            if any(abs(x-tx)<=48 and y<bottom for x,y in leaves):
                width=112 if bottom==64 else 80
                self.put(4,tx+8-width//2-2,14,width+4,bottom-12)
                leaves=[(x,y) for x,y in leaves if abs(x-tx)>=width//2]
        for edge in [0,1]:
            part=[(x,y) for x,y in leaves if (x>128)==edge]
            if part:
                bottom=max(y for x,y in part)+16
                w=112 if bottom==64 else 80
                x=min(u for u,y in part) if edge else max(u for u,y in part)+16-w
                self.put(4,x-2,14,w+4,max(16,bottom-12))
        for k in ('wood','woodend'):
            for x,y in groups.get(k,[]):
                if tiles.get((x-16,y)) in ('wood','woodend'):continue
                w=16
                while tiles.get((x+w,y)) in ('wood','woodend'): w+=16
                self.put(10,x,y,w,11)
        for k in ('soil','edge','wall','sandy','sand','top','ledge'):
            for x,y in groups.get(k,[]):
                # Each texture includes the corresponding 2x neural shading.
                l=max(0,x*s)
                r=min(self.size[0],(x+16)*s)
                dst=self.screen[y*s:(y+16)*s,l:r]
                tex=self.texture(8,16*s,16*s,False)[0][:,l-x*s:r-x*s]
                cv2.addWeighted(tex,.78,dst,.22,0,dst)
                if k in ('top','ledge'):self.put(9,x-1,y-2,18,11)
                if k=='sand':self.put(10,x,y,16,5)
        for k,(id,dy,h) in {'bag':(3,1,15),'button':(14,8,8),'sign':(11,0,16),'box':(12,0,16),'paw':(15,0,16)}.items():
            for x,y in groups.get(k,[]):self.put(id,x,y+dy,16,h)
        # Preserve sprite details over painted tiles. In particular, the game
        # blinks the hero after hits, so never invent a player when absent.
        detail=((c==66)|(c==79)|(c==184)|(c==181)|(c==108)|(c==254)|(c==255)).astype(np.uint8)
        detail[erase>0]=0
        for x,y in groups.get('box',[]):detail[y:y+16,max(x,0):x+16]=0
        detail[:41,:33]=0
        cv2.copyTo(color,cv2.resize(detail,self.size,interpolation=cv2.INTER_NEAREST),self.screen)
        hud=cv2.resize(self.screen[15*s:41*s,14*s:33*s],(38,52))
        cv2.rectangle(hud,(1,1),(35,34),(124,64,17),-1)
        cv2.rectangle(hud,(3,3),(33,32),(235,170,68),-1)
        cv2.line(hud,(5,5),(31,5),(255,247,205),2)
        for i in range(4):
            x=2+i*8
            cv2.rectangle(hud,(x,36),(x+7,50),(105,63,22),-1)
            if np.any(c[32:40,15+4*i:19+4*i]==92):
                cv2.rectangle(hud,(x+2,37),(x+5,48),(63,235,163),-1)
        icon=c[17:31,16:30]
        cv2.copyTo(cv2.resize(color[17*s:31*s,16*s:30*s],(28,28)),cv2.resize(((icon==66)|(icon==255)).astype(np.uint8),(28,28),interpolation=cv2.INTER_NEAREST),hud[4:32,4:32])
        self.screen[15*s:41*s,14*s:33*s]=cv2.resize(hud,(19*s,26*s),interpolation=cv2.INTER_LINEAR)
        for x,y in groups.get('spike',[]):self.put(17,x,y,16,16)
        for px,py,sprite,flip in martens:
            if sprite==16:self.put(16,px-9,py-17,18,17,flip)
            else:self.put(sprite,px-10,py-14,20,14,flip)
        for x,y,w,h in fires:self.put(13,x-1,y-1,w+2,h+2)
        if hero:
            x,y,w,h=hero
            px,py=x+w//2,y+h
            dx=dy=0
            if self.player:
                dx=px-self.player[0]+self.scroll-self.player[2]
                dy=py-self.player[1]
                if 0<abs(dx)<12:self.facing=dx<0
            self.player=px,py,self.scroll
            airborne=py<238 and np.all(c[py:py+2,max(0,px-3):px+4]==192)
            pose=0 if dy or airborne else (2 if dx and self.frame%10<6 else 1)
            self.put(pose,px-11,py-23,22,23,self.facing)
        return self.screen
