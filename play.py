"""Windows player. Keep keyboard input in Mesen, display a non-activating HD window."""
import os,sys,subprocess,time,ctypes as C,ctypes.wintypes as W,json
from threading import Thread,Event
os.environ['PYGAME_HIDE_SUPPORT_PROMPT']='1'
from nova import *
U,G=C.windll.user32,C.windll.gdi32
U.SetProcessDPIAware()
import pygame as pg
from time import perf_counter as now
for fn in (G.CreateCompatibleDC,G.CreateDIBSection,G.SelectObject,U.GetDC):
    fn.restype=C.c_void_p
G.CreateCompatibleDC.argtypes=[W.HDC]
G.SelectObject.argtypes=[W.HDC,W.HANDLE]
G.DeleteDC.argtypes=[W.HDC]
G.DeleteObject.argtypes=[W.HANDLE]
G.CreateDIBSection.argtypes=[W.HDC,C.c_void_p,W.UINT,C.c_void_p,W.HANDLE,W.DWORD]
U.PrintWindow.argtypes=[W.HWND,W.HDC,W.UINT]
U.ReleaseDC.argtypes=[W.HWND,W.HDC]
ROOT=BASE/'game'

def find(pid=None):
    result=[]
    @C.WINFUNCTYPE(W.BOOL,W.HWND,W.LPARAM)
    def visit(h,_):
        if U.IsWindowVisible(h):
            b=C.create_unicode_buffer(512)
            U.GetWindowTextW(h,b,512)
            owner=W.DWORD()
            U.GetWindowThreadProcessId(h,C.byref(owner))
            if not b.value.startswith('Mesen'):return True
            ours='nova' in b.value.lower()
            if not pid and not ours:
                import psutil
                try:
                    ours=any(Path(arg).name.lower()=='nova.nes' for arg in psutil.Process(owner.value).cmdline())
                except psutil.Error:pass
            if (pid==owner.value if pid else ours):
                result.append((h,b.value))
        return True
    U.EnumWindows(visit,0)
    return result[0] if result else (0,'')

class Capture:
    def __init__(self,h):
        self.h=h
        self.size=None
    def close(self):
        if self.size:
            G.SelectObject(self.dc,self.old)
            G.DeleteObject(self.bitmap)
            G.DeleteDC(self.dc)
            self.size=None
    def grab(self):
        rect=W.RECT()
        if not U.GetClientRect(self.h,C.byref(rect)):return
        w,h=rect.right,rect.bottom
        if w<256 or h<240 or U.IsIconic(self.h):return
        if self.size!=(w,h):
            self.close()
            info=(C.c_int32*11)(40,w,-h,1+(32<<16))
            dc=U.GetDC(self.h)
            self.dc=G.CreateCompatibleDC(dc)
            ptr=C.c_void_p()
            self.bitmap=G.CreateDIBSection(dc,info,0,C.byref(ptr),None,0)
            U.ReleaseDC(self.h,dc)
            if not self.bitmap:raise OSError('DIB')
            self.old=G.SelectObject(self.dc,self.bitmap)
            self.raw=np.ctypeslib.as_array((C.c_uint8*(w*h*4)).from_address(ptr.value)).reshape(h,w,4)
            self.size=w,h
        if not U.PrintWindow(self.h,self.dc,3):return
        G.GdiFlush()
        gh=min(round(w*240/256),h)
        gw=min(w,round(gh*256/240))
        s=(w-gw)//2
        arr=cv2.resize(self.raw[h-gh:,s:s+gw],(256,240),interpolation=cv2.INTER_NEAREST_EXACT)
        return cv2.cvtColor(arr,cv2.COLOR_BGRA2BGR)

class Feed:
    """Only keep the most recent frame. Capture overlaps CPU inference."""
    def __init__(self,h):
        self.cap=Capture(h)
        self.stop=Event()
        self.enabled=Event()
        self.ready=Event()
        self.latest=None
        self.worker=Thread(target=self.loop,daemon=True)
        self.worker.start()
    def loop(self):
        try:
            while not self.stop.is_set() and U.IsWindow(self.cap.h):
                if not self.enabled.wait(.05):continue
                t=now()
                a=self.cap.grab()
                if a is not None:
                    self.latest=(a,now()-t,t)
                    self.ready.set()
                self.stop.wait(max(0,.015-(now()-t)))
        finally:
            self.cap.close()
    def close(self):
        self.stop.set()
        self.worker.join(1)

def run(test=False):
    from prepare import prepare, test_folder
    prepare()
    proc=None
    h,title=find() if not test else (0,'')
    if not h:
        folder=test_folder() if test else ROOT
        cmd=['Mesen.exe','nova.nes','live.lua'] if test else ['Mesen.exe',str(ROOT/'nova.nes')]
        cmd[0]=str(folder/cmd[0])
        proc=subprocess.Popen(cmd,cwd=folder)
        for _ in range(150):
            h,title=find(proc.pid)
            if h:break
            time.sleep(.1)
    if not h:raise RuntimeError('Окно Mesen не найдено')
    print(h,title,flush=True)
    feed=Feed(h)
    cap=feed.cap
    pg.display.init()
    scale=max(2,min(4,(U.GetSystemMetrics(1)-80)//240,(U.GetSystemMetrics(0)-20)//256))
    engine=Renderer(scale=scale)
    w0,h0=engine.size
    x0=max(12,(U.GetSystemMetrics(0)-w0-550)//2)
    y0=max(40,(U.GetSystemMetrics(1)-h0)//2)
    os.environ['SDL_VIDEO_WINDOW_POS']=f'{x0},{y0}'
    win=pg.display.set_mode((w0,h0),pg.SHOWN)
    pixels=np.empty((h0,w0,4),np.uint8)
    surf=pg.image.frombuffer(pixels.data,engine.size,'BGRA')
    surf.set_alpha(None)
    overlay=pg.display.get_wm_info()['window']
    pg.display.set_caption('Nova HD   |   Tab — оригинал   •   Esc — убрать HD')
    U.SetWindowLongW(overlay,-20,U.GetWindowLongW(overlay,-20)|0x08000000)
    U.SetForegroundWindow(h)
    C.windll.winmm.timeBeginPeriod(1)
    start=now()
    stats=[]
    first=None
    shown=False
    reported=False
    changed=0
    last=None
    frame_n=0
    previous_time=None
    ages=[]
    try:
        while U.IsWindow(h):
            tick=now()
            if test and tick-start>22:break
            if any(e.type==pg.QUIT for e in pg.event.get()):break
            fg=U.GetForegroundWindow()
            if fg==overlay:U.SetForegroundWindow(h)
            if not test and fg not in (h,overlay):
                feed.enabled.clear()
                if shown:U.ShowWindow(overlay,0);shown=False
                time.sleep(.06)
                continue
            if fg in (h,overlay) and U.GetAsyncKeyState(27)&0x8000:break
            feed.enabled.set()
            if not feed.ready.wait(.06):continue
            feed.ready.clear()
            a,cost,origin=feed.latest
            if origin==previous_time:continue
            previous_time=origin
            t1=now()
            if not reported:
                print(cap.size,find(proc.pid if proc else None),flush=True)
                reported=True
            if fg in (h,overlay) and U.GetAsyncKeyState(9)&0x8000:
                out=cv2.resize(a,engine.size,interpolation=cv2.INTER_NEAREST)
            else:
                out=engine.render(a)
            t2=now()
            cv2.cvtColor(out,cv2.COLOR_BGR2BGRA,dst=pixels)
            win.blit(surf,(0,0))
            if not shown:
                U.SetWindowPos(overlay,-1,x0,y0,0,0,0x51)
                shown=True
            pg.display.flip()
            done=now()
            if test:
                if frame_n in (150,360):
                    rect=W.RECT()
                    U.GetWindowRect(overlay,C.byref(rect))
                    print('HD visible',U.IsWindowVisible(overlay),rect.left,rect.top,rect.right,rect.bottom,flush=True)
                if frame_n in [15,150,500] or (engine.active and len(stats) in [1,100,190,260]):
                    for key,val in [('src',a),('hd',out)]:
                        (BASE/f'local/{key}{frame_n}.png').write_bytes(cv2.imencode('.png',val)[1])
                if engine.active and (first is not None or (tick-start>8 and engine.player and engine.player[0]>56)):
                    if first is None:first=tick
                    stats.append([cost,t2-t1,done-t2,done-tick])
                    ages.append((done-origin)*1000)
                    if last is None or not np.array_equal(last,a):changed+=1
                    last=a
                    if len(stats)>=180:break
            frame_n+=1
    finally:
        C.windll.winmm.timeEndPeriod(1)
        feed.close()
        pg.display.quit()
        if test and proc and U.IsWindow(h):
            U.PostMessageW(h,0x10,0,0)
    if test:
        print('frames',frame_n,'live',len(stats),'changed',changed,flush=True)
        if stats:
            v=np.array(stats)*1000
            report=dict(samples=len(stats),changed=changed,elapsed=done-first,display_fps=len(stats)/(done-first),
                        changed_fps=changed/(done-first),median_ms=np.median(v,axis=0).tolist(),
                        p95_ms=np.percentile(v,95,axis=0).tolist(),size=cap.raw.shape[:2],
                        capture_to_flip_ms=np.percentile(ages,[50,95]).tolist())
            print(report,flush=True)
            (BASE/'local/live.json').write_text(json.dumps(report,indent=2))

if __name__=='__main__': run('--test' in sys.argv)
