"""Build tile references locally from the user's copy of Nova in an isolated Mesen."""
import json, shutil, subprocess, tempfile
from pathlib import Path
from capture import home, local, collect

def files():
    game=home/'game'
    for name in ('Mesen.exe','nova.nes'):
        if not (game/name).is_file():
            raise FileNotFoundError(f'Положите {name} в {game}')
    return game

def execute(script, target):
    game=files()
    local.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='capture-',dir=local) as td:
        root=Path(td)
        for name in ('Mesen.exe','nova.nes'):
            shutil.copyfile(game/name,root/name)
        config={'Version':'2.1.1','ConfigUpgrade':5,'Debug':{'ScriptWindow':{
            'AllowIoOsAccess':True,'AllowNetworkAccess':False}},'Audio':{'EnableAudio':False}}
        config['Nes']={'Port1':{'Type':'NesController'},'Port2':{'Type':'NesController'}}
        (root/'settings.json').write_text(json.dumps(config),encoding='utf-8')
        (root/'run.lua').write_text(script,encoding='ascii')
        proc=subprocess.run([str(root/'Mesen.exe'),'--testRunner','run.lua','nova.nes','--enableStdout'],
            cwd=root,timeout=90,capture_output=True,creationflags=subprocess.CREATE_NO_WINDOW)
        if proc.returncode or not (root/'frames.dat').is_file():
            raise RuntimeError('Ошибка теста Mesen. Нужны Mesen 2.1.1 и Nova 1.0.6a. '+proc.stdout.decode(errors='replace')[-600:])
        shutil.copyfile(root/'frames.dat',target)

def prepare():
    game=files()
    # Only initialise a fresh portable profile. Leave existing preferences intact.
    profile=game/'settings.json'
    if not profile.exists():
        keys={'A':62,'B':44,'Up':24,'Down':26,'Left':23,'Right':25,'Start':66,'Select':60}
        cfg={'Version':'2.1.1','ConfigUpgrade':5,
             'Nes':{'Port1':{'Type':'NesController','Mapping2':keys}},
             'Video':{'AspectRatio':'NoStretching','VideoFilter':'None','UseBilinearInterpolation':False}}
        with profile.open('x',encoding='utf-8') as f:json.dump(cfg,f)
    if (home/'patterns.npz').is_file():return
    print('Первый запуск. Собираю образцы леса из вашей игры...',flush=True)
    collect(0,reference=True)
    from patterns import build
    build()
    print('Готово.',flush=True)

def test_folder():
    # The benchmark must never send simulated input to the user's own game.
    folder=local/'benchmark'
    folder.mkdir(parents=True,exist_ok=True)
    for name in ('Mesen.exe','nova.nes'):
        shutil.copyfile(files()/name,folder/name)
    (folder/'settings.json').write_text(json.dumps({'Version':'2.1.1','ConfigUpgrade':5,
        'Nes':{'Port1':{'Type':'NesController'}},'Audio':{'EnableAudio':False}}))
    script=(home/'run.lua').read_text()
    actions=script[script.index('emu.addEventCallback'):script.index('end,emu.eventType.inputPolled)')]
    (folder/'live.lua').write_text('local n,run=0,0\n'+actions+'end,emu.eventType.inputPolled)\n'
        +'emu.addEventCallback(function() n=n+1 end,emu.eventType.endFrame)\n',encoding='ascii')
    return folder

if __name__=='__main__':prepare()
