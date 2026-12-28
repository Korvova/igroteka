"""Train a small two-frame 2x material shader on local Nova recordings, CPU only."""
from pathlib import Path
from time import perf_counter
import hashlib, random, sys, json
import numpy as np
import cv2
import torch
from torch import nn
from torch.nn import functional as F
import onnxruntime as ort
base=Path(__file__).resolve().parent
torch.set_num_threads(4)
cv2.setNumThreads(1)

def load(path):
    return cv2.imdecode(np.frombuffer(path.read_bytes(),np.uint8),1)

# The deterministic teacher shades individual NES materials, including fine edges.
# BGR for both OpenCV and the model. The fourth channel is foreground coverage.
def teacher(a):
    lut=np.zeros((256,4),np.float32)
    for code,r,g,b in [(192,166,225,252),(12,22,94,52),(92,148,220,48),
                        (247,149,81,41),(153,102,41,14),(234,248,166,46),
                        (79,56,40,60),(184,177,192,217),(255,255,255,239),
                        (66,17,57,151),(181,176,41,22),(108,81,24,30),(254,255,136,56)]:
        lut[code]=b,g,r,255 if code!=192 else 0
    c=lut[a[:,:,2]]
    soft=cv2.GaussianBlur(c,(5,5),1.05)
    edge=cv2.Sobel(soft[:,:,:3],cv2.CV_32F,1,0)+cv2.Sobel(soft[:,:,:3],cv2.CV_32F,0,1)
    c[:,:,:3]=c[:,:,:3]*.81+soft[:,:,:3]*.19+edge*.091
    hd=cv2.resize(c,None,fx=2,fy=2,interpolation=cv2.INTER_CUBIC)
    return np.clip(hd,0,255).astype(np.uint8)

def dataset():
    seen=set()
    train,test=[],[]
    for d in sorted((base/'local').glob('game*')):
        last=None
        for p in sorted(d.glob('*.png')):
            key=hashlib.blake2s(p.read_bytes()).digest()
            if last and key not in seen:
                (test if d.name=='game00' else train).append((p,last))
            seen.add(key)
            last=p
    print('unique train/test:',len(train),len(test),flush=True)
    return train,test

# ONNX protobuf encoder for this fixed Conv/Relu/DepthToSpace graph.
# No extra packages, downloads, or executable pickles.
def var(n):
    return bytes([n]) if n<128 else bytes([128|(n&127)])+var(n>>7)
def f(k,x):
    if isinstance(x,int): return var(k*8)+var(x)
    if isinstance(x,str): x=x.encode()
    return var(k*8+2)+var(len(x))+x
def info(name,dims):
    shape=b''.join(f(1,f(1,n)) for n in dims)
    return f(1,name)+f(2,f(1,f(1,1)+f(2,shape)))
def export(model,path):
    nodes,params=[],[]
    src='input'
    for i,layer in enumerate(model):
        dst=f'v{i}'
        n=f(1,src)+f(2,dst)
        if isinstance(layer,nn.Conv2d):
            for suffix,t in [('w',layer.weight),('b',layer.bias)]:
                name=dst+suffix
                n+=f(1,name)
                a=t.detach().cpu().contiguous().numpy()
                params.append(f(5,b''.join(f(1,d) for d in a.shape)+f(2,1)+f(8,name)+f(9,a.tobytes())))
            n+=f(4,'Conv')+f(5,f(1,'pads')+f(8,layer.padding[0])*4+f(20,7))
        elif isinstance(layer,nn.ReLU): n+=f(4,'Relu')
        else:
            n+=f(4,'DepthToSpace')+f(5,f(1,'blocksize')+f(3,2)+f(20,2))+f(5,f(1,'mode')+f(4,'CRD')+f(20,3))
        nodes.append(f(1,n))
        src=dst
    graph=b''.join(nodes)+f(2,'Nova2x')+b''.join(params)+f(11,info('input',[1,6,240,256]))+f(12,info(src,[1,4,480,512]))
    path.write_bytes(f(1,8)+f(2,'NovaHD')+f(7,graph)+f(8,f(2,13)))

def tensor(a):
    return torch.from_numpy(np.asarray(a)).float().permute(0,3,1,2)/255.
def batch(items):
    xs,ys=[],[]
    for p,q in items:
        a,b=load(p),load(q)
        x=random.randrange(209)
        y=random.randrange(193)
        if random.random()<.5: y=random.randrange(104,193)
        a,b=a[y:y+48,x:x+48],b[y:y+48,x:x+48]
        xs.append(np.concatenate((a,b),2))
        ys.append(teacher(a))
    return tensor(xs),tensor(ys)

def main():
    start=perf_counter()
    random.seed(2026)
    torch.manual_seed(2026)
    train,test=dataset()
    lite='--lite' in sys.argv
    width,k=(16,1) if lite else (24,3)
    model=nn.Sequential(nn.Conv2d(6,width,3,padding=1),nn.ReLU(),
        nn.Conv2d(width,width,k,padding=k//2),nn.ReLU(),nn.Conv2d(width,16,1),nn.PixelShuffle(2)).to(memory_format=torch.channels_last)
    path=base/'local'/('lite.onnx' if lite else 'nova.onnx')
    export(model,path)
    opts=ort.SessionOptions()
    opts.intra_op_num_threads=4
    ort.InferenceSession(str(path),opts,providers=['CPUExecutionProvider'])
    opt=torch.optim.AdamW(model.parameters(),lr=.005)
    vx,vy=batch(random.sample(test,32))
    def val():
        with torch.no_grad():
            return float((model(vx).clamp(0,1)-vy).abs().mean())
    first=val()
    steps=0
    for epoch in range(4):
        random.shuffle(train)
        for j in range(0,len(train),12):
            x,y=batch(train[j:j+12])
            out=model(x)
            # On still patches two different histories must yield the same shading.
            static=F.avg_pool2d((x[:,:3]-x[:,3:]).abs().mean(1,keepdim=True),5,1,2)<.001
            loss=F.smooth_l1_loss(out[:,:,6:-6,6:-6],y[:,:,6:-6,6:-6],beta=.06)
            if steps%3==0:
                stable=model(torch.cat([x[:,:3],x[:,:3]],1))
                loss=loss+.2*((out-stable).abs()*F.interpolate(static.float(),scale_factor=2)).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            steps+=1
            if steps%100==0: print(steps,val(),round(perf_counter()-start,1),flush=True)
        if epoch>0: opt.param_groups[0]['lr']*=.45
        export(model,path)
    session=ort.InferenceSession(str(path),opts,providers=['CPUExecutionProvider'])
    inp=tensor([np.concatenate([load(p) for p in test[0]],2)])
    feed={'input':inp.numpy()}
    check=session.run(None,feed)[0]
    diff=float(np.abs(check-model(inp).detach().numpy()).max())
    assert diff<.001,diff
    ms=[]
    for _ in range(100):
        t=perf_counter()
        session.run(None,feed)
        ms.append((perf_counter()-t)*1000)
    metrics=dict(train=len(train),validation=len(test),epochs=4,steps=steps,weights=sum(p.numel() for p in model.parameters()),
                 seconds=round(perf_counter()-start,1),mae_before=first,mae_after=val(),max_onnx_diff=diff,
                 median_inference_ms=float(np.median(ms)))
    print(metrics)
    (base/'local'/('lite.json' if lite else 'training.json')).write_text(json.dumps(metrics,indent=2))
if __name__=='__main__': main()
