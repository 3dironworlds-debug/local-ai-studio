"""Local model selection and supervised runtime. Does not install anything or alter model files.

Only a same-origin, token-confirmed local browser may initiate process changes.
Model metadata describes architectural limits; runtime acceptance is a separate observation.
"""
from __future__ import annotations
import json
import os
import secrets
import shutil
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import requests
from . import performance

ROOT = Path(__file__).resolve().parent.parent
CONFIG = ROOT / 'data' / 'model_manager.json'
LOCAL_PORT = 8080
TOKEN = secrets.token_urlsafe(30)
LOCK = threading.RLock()
PROCESS: subprocess.Popen | None = None
CURRENT: dict[str, Any] = {}
JOB: dict[str, Any] = {'state':'idle', 'log':[], 'details': '', 'attempts': []}
CANCEL = threading.Event()


def _load():
    try:
        obj=json.loads(CONFIG.read_text('utf-8'))
        return obj if isinstance(obj,dict) else {}
    except (OSError,ValueError):return {}


def _save(changes):
    CONFIG.parent.mkdir(exist_ok=True,parents=True)
    obj=_load();obj.update(changes)
    temp=CONFIG.with_suffix('.new')
    temp.write_text(json.dumps(obj,ensure_ascii=False,indent=2),'utf-8')
    temp.replace(CONFIG)
    return obj


def settings():return _load()


def _read_exact(f,n):
    if n<0 or n>16*1024*1024:raise ValueError('Invalid metadata length')
    b=f.read(n)
    if len(b)!=n:raise ValueError('Truncated GGUF metadata')
    return b


def _u64(f):return struct.unpack('<Q',_read_exact(f,8))[0]


def _metadata_value(f,kind,depth=0):
    if depth>4:raise ValueError('Invalid nested metadata')
    ints={0:('B',1),1:('b',1),2:('H',2),3:('h',2),4:('I',4),5:('i',4),6:('f',4),7:('?',1),10:('Q',8),11:('q',8),12:('d',8)}
    if kind in ints:
        fmt,size=ints[kind]
        return struct.unpack('<'+fmt,_read_exact(f,size))[0]
    if kind==8:
        count=_u64(f)
        if count>2**25:raise ValueError('String too large')
        if count>2*1024*1024:
            f.seek(count,1);return None
        return _read_exact(f,count).decode('utf-8','replace')
    if kind==9:
        child=struct.unpack('<I',_read_exact(f,4))[0];count=_u64(f)
        if count>5_000_000:raise ValueError('Metadata array too large')
        # Tokenizer vocab arrays may be immense; skip them without reading the model weights.
        if child in ints:
            f.seek(ints[child][1]*count,1);return None
        for _ in range(count):_metadata_value(f,child,depth+1)
        return None
    raise ValueError(f'Unknown GGUF metadata field type {kind}')


def gguf_metadata(path:Path):
    fields={}
    with path.open('rb') as f:
        if f.read(4)!=b'GGUF':raise ValueError('فایل انتخابی GGUF معتبر نیست')
        version=struct.unpack('<I',_read_exact(f,4))[0]
        if not 2<=version<=4:raise ValueError(f'Unsupported GGUF version {version}')
        _tensor_count=_u64(f);meta_count=_u64(f)
        if meta_count>200000:raise ValueError('Invalid GGUF metadata count')
        for _ in range(meta_count):
            size=_u64(f)
            if not 0<size<4096:raise ValueError('Invalid GGUF metadata key')
            key=_read_exact(f,size).decode('utf-8','replace')
            typ=struct.unpack('<I',_read_exact(f,4))[0]
            val=_metadata_value(f,typ)
            if val is not None:fields[key]=val
    arch=fields.get('general.architecture','unknown')
    ctx=fields.get(f'{arch}.context_length')
    if not isinstance(ctx,int) or ctx<128:ctx=None
    return fields,arch,ctx


def _positive_int(obj,key):
    v=obj.get(key)
    return v if type(v)==int and 128<=v<=16_000_000 else None


def hf_metadata(folder:Path):
    cfg=folder/'config.json'
    if not cfg.is_file():raise ValueError('پوشهٔ safetensors باید فایل config.json داشته باشد')
    d=json.loads(cfg.read_text('utf-8'))
    if not isinstance(d,dict):raise ValueError('Invalid config.json')
    model_ctx=next((_positive_int(d,key) for key in ('max_position_embeddings','max_sequence_length','seq_length','n_positions','model_max_length') if _positive_int(d,key)),None)
    text=d.get('text_config')
    if model_ctx is None and isinstance(text,dict):model_ctx=next((_positive_int(text,key) for key in ('max_position_embeddings','max_sequence_length','seq_length') if _positive_int(text,key)),None)
    files=sorted(folder.glob('*.safetensors'))
    if not files:raise ValueError('فایل safetensors در این پوشه پیدا نشد')
    # Also reject incomplete model shards explicitly when an index lists them.
    index=folder/'model.safetensors.index.json'
    if index.is_file():
        ref=json.loads(index.read_text('utf-8')).get('weight_map',{})
        required={str(name) for name in ref.values()}
        missing=sorted(name for name in required if not (folder/name).is_file())
        if missing:raise ValueError('تکه‌های مدل ناقص‌اند: '+', '.join(missing[:5]))
    return d,model_ctx,files


def _estimate_kv(data:dict,ctx:int,gguf=False):
    def num(*names):
        for name in names:
            a=data.get(name)
            if type(a)==int and a>0:return a
        return None
    if gguf:
        arch=data.get('general.architecture','')
        layers=num(f'{arch}.block_count');heads=num(f'{arch}.attention.head_count');kv=num(f'{arch}.attention.head_count_kv') or heads
        embedding=num(f'{arch}.embedding_length');hd=num(f'{arch}.attention.key_length') or (embedding//heads if embedding and heads else None)
    else:
        text=data.get('text_config') if isinstance(data.get('text_config'),dict) else data
        layers=num('num_hidden_layers','n_layer') or text.get('num_hidden_layers') if isinstance(text,dict) else None
        heads=text.get('num_attention_heads') if isinstance(text,dict) else None
        kv=text.get('num_key_value_heads',heads) if isinstance(text,dict) else None
        embedding=text.get('hidden_size') if isinstance(text,dict) else None
        hd=text.get('head_dim') if isinstance(text,dict) else None
        if not hd and embedding and heads:hd=embedding//heads
    if all(type(x)==int and x>0 for x in (layers,kv,hd)):
        return round(ctx*layers*kv*hd*4/(1024**3),2)  # fp16 key + fp16 value
    return None


def inspect(path:str):
    p=Path(path).expanduser()
    if not p.exists():raise ValueError('مسیر انتخابی وجود ندارد')
    if p.is_dir():
        cfg,ctx,files=hf_metadata(p)
        size=sum(f.stat().st_size for f in files)
        desc={'path':str(p.resolve()),'name':p.name,'engine':'transformers','format':'safetensors','file_count':len(files),
              'weights_gib':round(size/1024**3,2),'declared_context':ctx,'architecture':str(cfg.get('architectures',cfg.get('model_type','unknown'))),
              'config_path':str(p/'config.json'),'vision_possible':bool(cfg.get('vision_config') or cfg.get('image_token_id'))}
        desc['kv_32k_gib_estimate']=_estimate_kv(cfg,32768)
    else:
        if p.suffix.lower()!='.gguf' or p.name.lower().endswith('.tmp'):raise ValueError('فقط فایل کامل .gguf را انتخاب کنید')
        fields,arch,ctx=gguf_metadata(p)
        size=p.stat().st_size
        if size<1024*1024:raise ValueError('فایل GGUF کوچک یا ناقص است')
        desc={'path':str(p.resolve()),'name':p.name,'engine':'llama.cpp','format':'gguf','file_count':1,
              'weights_gib':round(size/1024**3,2),'declared_context':ctx,'architecture':arch,
              'vision_possible':False,'kv_32k_gib_estimate':_estimate_kv(fields,32768,True)}
        mmproj=p.parent/'mmproj.gguf'
        if mmproj.is_file() and mmproj.stat().st_size>1024*1024:
            desc['mmproj_path']=str(mmproj.resolve());desc['vision_possible']=True
    desc['context_note']='کانتکست اعلامی از متادیتای مدل است؛ حداکثر اجرایی فقط با آزمایش روی دستگاه مشخص می‌شود.'
    desc['runtime_advice']=('وزن‌های این مدل بزرگ‌تر از منابع ۳۲GB RAM و ۱۲GB VRAM است؛ '
                            'اجرای safetensors ممکن است به offload دیسک و سرعت بسیار کم نیاز داشته باشد.'
                            if desc['format']=='safetensors' and desc['weights_gib']>35
                            else 'برآورد KV تقریبی است؛ مصرف واقعی ممکن است متفاوت باشد.')
    return desc


def choose_native(kind:str):
    if kind not in ('gguf','safetensors','exe','root'):raise ValueError('Invalid picker type')
    try:
        import tkinter as tk
        from tkinter import filedialog
        top=tk.Tk();top.withdraw();top.attributes('-topmost',True)
        try:
            if kind in ('safetensors','root'):selected=filedialog.askdirectory(parent=top,title='انتخاب پوشهٔ مدل' if kind=='safetensors' else 'انتخاب پوشهٔ موتور llama.cpp')
            else:
                opts=[('مدل GGUF','*.gguf'),('همهٔ فایل‌ها','*.*')] if kind=='gguf' else [('برنامهٔ اجرایی','*.exe'),('همهٔ فایل‌ها','*.*')]
                selected=filedialog.askopenfilename(parent=top,title='انتخاب فایل',filetypes=opts)
        finally:top.destroy()
        return {'path':selected or '', 'cancelled':not bool(selected)}
    except Exception as ex:
        raise RuntimeError('پنجرهٔ انتخاب ویندوز در این اجرا در دسترس نیست؛ مسیر را دستی وارد کنید: '+str(ex))


def discover(folder:str):
    """Shallow, bounded scan of a user-selected model directory; never searches whole drives."""
    root=Path(folder).expanduser()
    if not root.is_dir():raise ValueError('پوشهٔ معتبر انتخاب کنید')
    items=[];visited=0
    def visit(p:Path,depth:int):
        nonlocal visited
        if visited>=3500 or len(items)>=120:return
        try:entries=sorted(p.iterdir(),key=lambda x:x.name.lower())
        except (PermissionError,OSError):return
        for f in entries:
            visited+=1
            if visited>3500 or len(items)>=120:break
            if f.is_symlink():continue
            if f.is_file() and f.suffix.lower()=='.gguf' and 'mmproj' not in f.name.lower() and f.stat().st_size>=1024*1024:
                items.append({'path':str(f.resolve()),'name':f.name,'format':'gguf'})
            elif f.is_dir() and depth<2:
                if (f/'config.json').is_file() and any(f.glob('*.safetensors')):
                    items.append({'path':str(f.resolve()),'name':f.name,'format':'safetensors'})
                else:visit(f,depth+1)
    visit(root,0)
    exes=[str(p.resolve()) for p in (root/'llama-server.exe',root/'llama.cpp'/'llama-server.exe') if p.is_file()]
    _save({'model_root':str(root.resolve())})
    return {'models':items,'exe_path':exes[0] if exes else '', 'scanned_entries':visited,'truncated':visited>=3500 or len(items)>=120}


def validate_exe(path:str):
    p=Path(path).expanduser()
    if not p.is_file() or p.name.lower()!='llama-server.exe':raise ValueError('فایل llama-server.exe معتبر انتخاب کنید')
    return str(p.resolve())


def gpu_info():
    result={'detected':False}
    try:
        p=subprocess.run(['nvidia-smi','--query-gpu=name,memory.total,memory.free,memory.used,utilization.gpu','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=4,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        if p.returncode==0 and p.stdout.strip():
            parts=[x.strip() for x in p.stdout.splitlines()[0].split(',')]
            result={'detected':True,'name':parts[0],'vram_total_mib':int(parts[1]),'vram_free_mib':int(parts[2]),
                    'vram_used_mib':int(parts[3]),'gpu_util_percent':int(parts[4].removesuffix('%').strip())}
    except (OSError,ValueError,subprocess.TimeoutExpired):pass
    try:
        if sys.platform=='win32':
            import ctypes
            from ctypes import wintypes
            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_=[('dwLength',wintypes.DWORD),('dwMemoryLoad',wintypes.DWORD),
                          ('ullTotalPhys',ctypes.c_ulonglong),('ullAvailPhys',ctypes.c_ulonglong),
                          ('ullTotalPageFile',ctypes.c_ulonglong),('ullAvailPageFile',ctypes.c_ulonglong),
                          ('ullTotalVirtual',ctypes.c_ulonglong),('ullAvailVirtual',ctypes.c_ulonglong),
                          ('ullAvailExtendedVirtual',ctypes.c_ulonglong)]
            mem=MEMORYSTATUSEX();mem.dwLength=ctypes.sizeof(mem)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(mem)):
                result['ram_total_gib']=round(mem.ullTotalPhys/1024**3,1)
                result['ram_available_gib']=round(mem.ullAvailPhys/1024**3,1)
        elif Path('/proc/meminfo').exists():
            values={}
            for line in Path('/proc/meminfo').read_text().splitlines():
                key,_,rest=line.partition(':')
                if key in ('MemAvailable','MemTotal'):
                    values[key]=int(rest.strip().split()[0])/1024**2
            if 'MemTotal' in values:result['ram_total_gib']=round(values['MemTotal'],1)
            if 'MemAvailable' in values:result['ram_available_gib']=round(values['MemAvailable'],1)
    except (OSError,ValueError,AttributeError):pass
    return result


def _health():
    try:
        r=requests.get(f'http://127.0.0.1:{LOCAL_PORT}/health',timeout=2)
        if r.status_code==200:return True
    except requests.RequestException:pass
    return False


def current_status():
    with LOCK:
        active=PROCESS is not None and PROCESS.poll() is None
        if not active and JOB.get('state')=='running':JOB['state']='exited';JOB['details']='فرایند مدل متوقف شده است؛ لاگ را بررسی کنید.'
        info=dict(CURRENT);job={**JOB,'log':list(JOB.get('log',[]))[-25:],'attempts':list(JOB.get('attempts',[]))}
    return {'active':active,'owned':active,'current':info,'job':job,'gpu':gpu_info(),'settings':settings(),
            'acceleration':_acceleration_status(info),
            'external_server':_health() and not active}




def _acceleration_status(info):
    path=info.get('cmd',[None])[0] if info.get('engine')=='llama.cpp' else None
    if path:
        try:
            cap=performance.capabilities(path)
            return {'backend':cap['device_status'],'device_details':cap['devices'],
                    'message':performance.acceleration_message(cap,gpu_info().get('detected',False))}
        except (OSError,ValueError):pass
    return {'backend':'unverified','message':'CUDA acceleration not verified for the active server.'}

def _log(msg):
    with LOCK:
        JOB['log'].append(str(msg)[:500]);JOB['log']=JOB['log'][-100:]


def stop():
    global PROCESS,CURRENT
    CANCEL.set()
    with LOCK:
        p=PROCESS
        in_progress=JOB.get('state') in ('starting','loading')
    if p is None or p.poll() is not None:
        if in_progress:
            with LOCK:JOB['state']='stopped';JOB['details']='راه‌اندازی لغو شد'
            return {'stopped':True,'message':'درخواست لغو ارسال شد'}
        return {'stopped':False,'message':'برنامه سرور متعلق به Local AI Studio در حال اجرا نیست'}
    try:
        p.terminate();p.wait(timeout=12)
    except subprocess.TimeoutExpired:
        p.kill();p.wait(timeout=5)
    with LOCK:
        if PROCESS is p:PROCESS=None;CURRENT={}
        JOB['state']='stopped'
    return {'stopped':True}


def _candidate_contexts(meta,mode,ctx_cap):
    declared=meta['declared_context'] or 8192
    if mode=='auto':
        # Conservative resource-aware ceiling; only a prediction, not validation.
        # Keep headroom for Windows, Python, activations and GPU display memory.
        gpu=gpu_info()
        ram=gpu.get('ram_available_gib',18.0)
        vram=gpu.get('vram_free_mib',0)/1024
        budget=max(0.0,ram-5.0)+max(0.0,vram-2.0)-meta['weights_gib']*1.12-2.0
        kv32=meta.get('kv_32k_gib_estimate')
        if kv32 and kv32>0:
            possible=int(32768*max(0.5,budget)/kv32)
            # Round down to power-of-two sized candidate to avoid over-promising.
            power=2**max(10,possible.bit_length()-1)
            target=min(declared,power)
        else:
            target=min(declared,32768)
        # For disk-offloaded HF models, no reliable full-context budget estimate.
        if meta['format']=='safetensors':target=min(target,32768)
        target=max(2048,target)
    elif mode=='safe':target=min(declared,16384)
    elif mode=='balanced':target=min(declared,32768)
    elif mode=='max':target=declared
    elif mode=='custom':
        if type(ctx_cap)!=int or not (1024<=ctx_cap<=1_048_576):raise ValueError('مقدار سفارشی کانتکست نامعتبر است')
        target=min(ctx_cap,declared)
    else:raise ValueError('حالت کانتکست نامعتبر است')
    if target<1024:raise ValueError('کانتکست مدل در متادیتا مشخص نیست؛ عددی معتبر انتخاب کنید')
    vals=[target]
    while vals[-1]>2048:
        reduced=max(2048,vals[-1]//2)
        if reduced==vals[-1]:break
        vals.append(reduced)
    return vals


def _check_hf_env(interpreter:str):
    p=Path(interpreter)
    if not p.is_file():raise ValueError('برای safetensors ابتدا محیط اختیاری .venv-hf را آماده کنید')
    check=subprocess.run([str(p),'-c','import torch,transformers,accelerate,fastapi,uvicorn,safetensors;print(torch.__version__)'],
                         capture_output=True,text=True,timeout=35,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    if check.returncode:raise ValueError('وابستگی‌های موتور Transformers کامل نیست: '+check.stderr[-350:])


def _launch_worker(meta,exe_path,mode,custom_ctx,gpu_layers,hf_python,vision,profile='balanced',cache='q8_0'):
    global PROCESS,CURRENT
    try:
        contexts=_candidate_contexts(meta,mode,custom_ctx)
        if meta['format']=='gguf':exe=validate_exe(exe_path)
        else:
            exe=None
            _check_hf_env(hf_python)
        if gpu_layers != 'auto' and (type(gpu_layers)!=int or not (0<=gpu_layers<=200)):
            raise ValueError('GPU layers must be auto or 0..200')
        capability=performance.capabilities(exe) if exe else {}
        if exe:
            advice=performance.acceleration_message(capability,gpu_info().get('detected',False))
            _log(advice)
            if capability.get('cpu_only') and gpu_layers!=0 and gpu_info().get('detected',False):
                raise ValueError('llama-server appears CPU-only. Please select a CUDA-enabled llama.cpp build, or set GPU layers to 0.')
        for ctx in contexts:
            if CANCEL.is_set():
                with LOCK:JOB['state']='stopped';JOB['details']='راه‌اندازی توسط کاربر لغو شد'
                return
            with LOCK:JOB['state']='loading';JOB['details']=f'تلاش با {ctx:,} توکن'
            _log(f'Attempting {ctx:,} tokens')
            if meta['format']=='gguf':
                cmd=performance.build_gguf_args(exe,meta['path'],ctx,gpu_layers,profile,cache,
                     meta.get('mmproj_path') if vision else None,capability)
            else:
                cmd=[hf_python,'-m','backend.hf_server','--model',meta['path'],'--port',str(LOCAL_PORT),'--context',str(ctx)]
            logfile=ROOT/'data'/'model_server.log';logfile.parent.mkdir(exist_ok=True,parents=True)
            with logfile.open('ab') as log:
                log.write(('\n\n=== '+time.strftime('%Y-%m-%d %H:%M:%S')+' '+str(ctx)+' ===\n').encode())
                flags=getattr(subprocess,'CREATE_NO_WINDOW',0)
                p=subprocess.Popen(cmd,cwd=str(ROOT if meta['format']=='safetensors' else Path(exe).parent),
                                   stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,creationflags=flags)
            with LOCK:PROCESS=p
            # Loading large models with CPU offload can take several minutes.
            timeout=190 if meta['format']=='gguf' else 420
            begun=time.monotonic();healthy=False
            while time.monotonic()-begun<timeout:
                if CANCEL.is_set() or p.poll() is not None:break
                if _health():healthy=True;break
                time.sleep(1.5)
            if healthy and CANCEL.is_set():healthy=False
            if healthy:
                # The /props or /slots endpoint can report actual effective context.
                real_ctx=ctx
                try:
                    props=requests.get(f'http://127.0.0.1:{LOCAL_PORT}/props',timeout=3).json()
                    reported=props.get('default_generation_settings',{}).get('n_ctx')
                    if type(reported)==int and reported>0:real_ctx=reported
                except Exception:pass
                with LOCK:
                    CURRENT={'model':meta,'context_configured':ctx,'context_reported':real_ctx,
                             'context_verified':'startup_only','vision':vision and bool(meta.get('mmproj_path')),
                             'engine':meta['engine'],'pid':p.pid,'cmd':cmd,'profile':profile,'kv_cache':cache,'started':time.time()}
                    JOB['state']='running';JOB['details']='سرور آماده است؛ ظرفیت پردازش در طول پاسخ‌های بلند هنوز سنجیده نشده است.'
                    JOB['attempts'].append({'context':ctx,'result':'started'})
                _log('Ready. Context accepted at startup; NOT an end-to-end full-context benchmark.')
                _save({'last_model':meta['path'],'exe_path':exe_path,'mode':mode,'gpu_layers':gpu_layers,'hf_python':hf_python,'profile':profile,'kv_cache':cache})
                return
            with LOCK:JOB['attempts'].append({'context':ctx,'result':'cancelled' if CANCEL.is_set() else 'failed'})
            if p.poll() is None:
                p.terminate()
                try:p.wait(timeout=6)
                except subprocess.TimeoutExpired:p.kill();p.wait(timeout=5)
            _log(f'Load failed at {ctx:,} (exit={p.returncode}); see data/model_server.log')
            with LOCK:PROCESS=None
            if CANCEL.is_set():
                with LOCK:JOB['state']='stopped';JOB['details']='راه‌اندازی توسط کاربر لغو شد'
                return
        raise RuntimeError('هیچ‌یک از ظرفیت‌های امتحان‌شده راه‌اندازی نشد. لاگ data/model_server.log را بررسی کنید.')
    except Exception as ex:
        with LOCK:JOB['state']='error';JOB['details']=f'{type(ex).__name__}: {ex}'[:900]
        _log(JOB['details'])


def launch(path:str,exe_path:str='',mode:str='auto',custom_ctx:int|None=None,gpu_layers:str|int='auto',hf_python:str='',vision:bool=False,profile:str='balanced',cache:str='q8_0'):
    global JOB
    meta=inspect(path)
    if profile not in ('balanced','fast','low_memory') or cache not in ('f16','q8_0','q4_0'):
        raise ValueError('Invalid performance settings')
    if meta['format']=='safetensors' and vision:
        raise ValueError('بینایی در موتور Transformers این نسخه پیاده‌سازی نشده است؛ ابتدا آن را خاموش کنید')
    with LOCK:
        replacing=bool(PROCESS and PROCESS.poll() is None)
        busy=JOB.get('state') in ('loading','starting')
    if busy:raise ValueError('مدل قبلی هنوز در حال راه‌اندازی است؛ ابتدا آن را متوقف کنید')
    if replacing:stop()  # Only terminate the child that this application started.
    with LOCK:
        if _health():raise ValueError('پورت 8080 توسط سرور دیگری اشغال شده است؛ آن را دستی ببندید')
        if JOB.get('state') in ('loading','starting'):raise ValueError('راه‌اندازی دیگری در جریان است')
        CANCEL.clear()
        JOB={'state':'starting','details':'در حال آماده‌سازی','log':[],'attempts':[]}
    thread=threading.Thread(target=_launch_worker,args=(meta,exe_path,mode,custom_ctx,gpu_layers,hf_python,vision,profile,cache),daemon=True)
    thread.start()
    return {'accepted':True,'model':meta,'message':'راه‌اندازی در پس‌زمینه آغاز شد'}
