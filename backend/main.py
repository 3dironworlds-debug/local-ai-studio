"""FastAPI application. Serve UI and Python APIs on 127.0.0.1:7860."""
from __future__ import annotations
import json
import time
from pathlib import Path
from typing import Any
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from . import agent, store, workspace, intelligence, model_manager

store.initialize()
APP_ROOT=Path(__file__).resolve().parent.parent
app=FastAPI(title='Local AI Studio',docs_url='/api/docs',redoc_url=None)

@app.middleware('http')
async def local_only(request:Request,call_next):
    # This is a personal local desktop application, not an exposed multi-user service.
    from fastapi.responses import JSONResponse
    hostname=(request.headers.get('host','').split(':')[0]).lower()
    if hostname not in ('127.0.0.1','localhost','testserver'):
        return JSONResponse({'detail':'Only localhost is supported'},status_code=403)
    origin=request.headers.get('origin')
    if origin:
        from urllib.parse import urlparse
        parsed=urlparse(origin)
        if parsed.hostname not in ('127.0.0.1','localhost') or parsed.port not in (7860,None):
            return JSONResponse({'detail':'Cross-origin requests are forbidden'},status_code=403)
    return await call_next(request)

class ChatRequest(BaseModel):
    message:str=Field('',max_length=150000)
    attachments:list[str]=Field(default_factory=list,max_length=25)
    allow_python:bool=False
    enable_vision:bool=False
    mode:str=Field('balanced',pattern='^(quick|balanced|deep)$')
    language:str=Field('fa',pattern='^(fa|en)$')
class RenameRequest(BaseModel):
    title:str=Field(min_length=1,max_length=90)

class MemoryRequest(BaseModel):
    text:str=Field('',max_length=2500)
class TextRequest(BaseModel):
    text:str=Field('',max_length=150000)

@app.get('/api/status')
def status():return agent.status()

@app.get('/api/chats')
def chats():return {'chats':store.all_chats()}

@app.post('/api/chats')
def create_chat():return {'id':store.new_chat()}

@app.get('/api/chats/{cid}')
def chat_history(cid:str):
    try:return {'messages':store.chat_messages(cid)}
    except KeyError:raise HTTPException(status_code=404,detail='Chat not found')

@app.patch('/api/chats/{cid}')
def rename_chat(cid:str,payload:RenameRequest):
    try:return {'title':store.rename_chat(cid,payload.title)}
    except KeyError:raise HTTPException(status_code=404,detail='Chat not found')
    except ValueError as ex:raise HTTPException(status_code=400,detail=str(ex))

@app.get('/api/chats/{cid}/context-library')
def context_library(cid:str):
    try:
        library=store.context_library_stats(cid)
        library['server']=agent.status()
        return library
    except KeyError:raise HTTPException(status_code=404,detail='Chat not found')

@app.get('/api/chats/{cid}/memory/search')
def memory_search(cid:str,q:str='',limit:int=6):
    try:
        store.ensure_chat(cid)
        return {'matches':store.search_memory(cid,q,limit)}
    except KeyError:raise HTTPException(status_code=404,detail='Chat not found')

@app.get('/api/chats/{cid}/stats')
def chat_stats(cid:str):
    try:return store.chat_stats(cid)
    except KeyError:raise HTTPException(status_code=404,detail='Chat not found')

@app.get('/api/chats/{cid}/messages/search')
def search_chat(cid:str,q:str='',limit:int=30):
    try:return {'results':store.search_messages(cid,q,limit)}
    except KeyError:raise HTTPException(status_code=404,detail='Chat not found')

@app.get('/api/chats/{cid}/history/export')
def export_history(cid:str,format:str='md'):
    try:rows=store.chat_messages(cid)
    except KeyError:raise HTTPException(status_code=404,detail='Chat not found')
    from fastapi.responses import Response
    from datetime import datetime,timezone
    if format=='json':
        content=json.dumps(rows,ensure_ascii=False,indent=2)
        return Response(content=content,media_type='application/json; charset=utf-8',headers={'Content-Disposition':'attachment; filename="chat-history.json"'})
    if format!='md':raise HTTPException(status_code=400,detail='Invalid export format')
    parts=['# Local AI Studio — Conversation export\n']
    for row in rows:
        when=datetime.fromtimestamp(row['created'],timezone.utc).strftime('%Y-%m-%d %H:%M UTC')
        parts.append(f'\n## {"User" if row["role"]=="user" else "Assistant"} — {when}\n\n'+row['content']+'\n')
        if row['attachments']!='[]':parts.append('\nAttachments: `'+row['attachments']+'`\n')
    return Response(content='\n'.join(parts),media_type='text/markdown; charset=utf-8',headers={'Content-Disposition':'attachment; filename="chat-history.md"'})

@app.delete('/api/chats/{cid}')
def delete_chat(cid:str):
    try:store.delete_chat(cid);return {'ok':True}
    except KeyError:raise HTTPException(status_code=404,detail='Chat not found')

@app.post('/api/chats/{cid}/send')
def send(cid:str,payload:ChatRequest):
    try:store.ensure_chat(cid)
    except KeyError:raise HTTPException(status_code=404,detail='Chat not found')
    return StreamingResponse(agent.chat(cid,payload.message,payload.attachments,payload.allow_python,payload.mode,payload.enable_vision,payload.language),
        media_type='text/event-stream',headers={'Cache-Control':'no-cache, no-transform','X-Accel-Buffering':'no'})

@app.post('/api/chats/{cid}/upload')
def upload(cid:str,file:UploadFile=File(...)):
    try:
        store.ensure_chat(cid)
        return workspace.save_upload(cid,file.filename or 'file',file.file)
    except KeyError:raise HTTPException(status_code=404,detail='Chat not found')
    except (ValueError,FileNotFoundError) as exc:raise HTTPException(status_code=400,detail=str(exc))
    finally:file.file.close()

@app.get('/api/chats/{cid}/files')
def files(cid:str):
    try:return {'files':workspace.file_list(cid)}
    except KeyError:raise HTTPException(status_code=404,detail='Chat not found')

@app.get('/api/chats/{cid}/search')
def find(cid:str,q:str='',limit:int=12):
    try:
        store.ensure_chat(cid)
        return {'results':store.search(cid,q,limit)}
    except KeyError:raise HTTPException(status_code=404,detail='Chat not found')

@app.get('/api/chats/{cid}/inspect')
def inspect(cid:str,path:str):
    try:return workspace.inspect_project(cid,path)
    except KeyError:raise HTTPException(status_code=404,detail='Chat not found')
    except (ValueError,OSError) as exc:raise HTTPException(status_code=400,detail=str(exc))

@app.get('/api/chats/{cid}/outline')
def outline(cid:str,path:str):
    try:return intelligence.outline(workspace.secure(cid,path),path)
    except KeyError:raise HTTPException(status_code=404,detail='Chat not found')
    except (ValueError,OSError) as ex:raise HTTPException(status_code=400,detail=str(ex))

@app.get('/api/chats/{cid}/map')
def project_map(cid:str,path:str):
    try:
        directory,_=workspace._project_root(cid,path)
        return intelligence.project_map(workspace.root(cid),directory)
    except KeyError:raise HTTPException(status_code=404,detail='Chat not found')
    except (ValueError,OSError) as ex:raise HTTPException(status_code=400,detail=str(ex))

@app.get('/api/chats/{cid}/revisions')
def revisions(cid:str):
    try:return {'revisions':store.revisions(cid)}
    except KeyError:raise HTTPException(status_code=404,detail='Chat not found')

@app.get('/api/chats/{cid}/diff')
def diff(cid:str,revision_id:int|None=None):
    try:return workspace.revision_diff(cid,revision_id)
    except KeyError:raise HTTPException(status_code=404,detail='Chat not found')
    except (ValueError,OSError) as ex:raise HTTPException(status_code=400,detail=str(ex))

@app.post('/api/chats/{cid}/undo')
def undo(cid:str):
    try:return workspace.undo_edit(cid)
    except KeyError:raise HTTPException(status_code=404,detail='Chat not found')
    except (ValueError,OSError) as ex:raise HTTPException(status_code=400,detail=str(ex))

@app.get('/api/chats/{cid}/read')
def read(cid:str,path:str,start:int=1,lines:int=100):
    try:return workspace.read_file(cid,path,start,lines)
    except KeyError:raise HTTPException(status_code=404,detail='Chat not found')
    except (ValueError,OSError):raise HTTPException(status_code=400,detail='Invalid file or path')

@app.get('/api/chats/{cid}/download')
def download(cid:str,path:str):
    try:
        p=workspace.secure(cid,path)
        if not p.is_file():raise ValueError('No such file')
        return FileResponse(p,filename=p.name,media_type='application/octet-stream')
    except KeyError:raise HTTPException(status_code=404,detail='Chat not found')
    except (ValueError,OSError):raise HTTPException(status_code=400,detail='Invalid file path')

@app.post('/api/chats/{cid}/export')
def export(cid:str):
    try:return workspace.make_zip(cid,'chat-project-export.zip')
    except KeyError:raise HTTPException(status_code=404,detail='Chat not found')

@app.get('/api/memory')
def get_memory():return {'text':store.memory_get()}
@app.put('/api/memory')
def put_memory(request:MemoryRequest):return {'text':store.memory_set(request.text)}
@app.post('/api/tokens')
def tokens(request:TextRequest):
    n,source=agent.count_text(request.text)
    return {'count':n,'source':source}

# Explicit user-operated model manager: process-changing operations require a
# per-process token obtained only by the locally served UI (not a general API).
class ModelPath(BaseModel):
    path:str=Field(min_length=1,max_length=2000)
class ModelLaunch(BaseModel):
    path:str=Field(min_length=1,max_length=2000)
    exe_path:str=Field('',max_length=2000)
    mode:str=Field('auto',pattern='^(auto|safe|balanced|max|custom)$')
    context:int|None=None
    gpu_layers:str|int='auto'
    profile:str=Field('balanced',pattern='^(balanced|fast|low_memory)$')
    kv_cache:str=Field('q8_0',pattern='^(f16|q8_0|q4_0)$')
    hf_python:str=Field('',max_length=2000)
    vision:bool=False

def _model_admin(request:Request):
    if request.headers.get('X-Local-Studio-Token')!=model_manager.TOKEN:
        raise HTTPException(status_code=403,detail='Action requires confirmation from the local interface')

@app.get('/api/models/security')
def model_security():
    return {'token':model_manager.TOKEN}

@app.get('/api/models/info')
def models_info():return model_manager.current_status()

@app.post('/api/models/browse')
def models_browse(request:Request,kind:str='gguf'):
    _model_admin(request)
    try:return model_manager.choose_native(kind)
    except (ValueError,RuntimeError) as ex:raise HTTPException(400,str(ex))

@app.post('/api/models/inspect')
def models_inspect(payload:ModelPath,request:Request):
    _model_admin(request)
    try:return model_manager.inspect(payload.path)
    except (ValueError,OSError,UnicodeError) as ex:raise HTTPException(400,str(ex))

@app.post('/api/models/discover')
def models_discover(payload:ModelPath,request:Request):
    _model_admin(request)
    try:return model_manager.discover(payload.path)
    except (ValueError,OSError) as ex:raise HTTPException(400,str(ex))

@app.post('/api/models/start')
def models_start(payload:ModelLaunch,request:Request):
    _model_admin(request)
    try:
        return model_manager.launch(payload.path,payload.exe_path,payload.mode,payload.context,
                                    payload.gpu_layers,payload.hf_python,payload.vision,payload.profile,payload.kv_cache)
    except (ValueError,OSError) as ex:raise HTTPException(400,str(ex))

@app.post('/api/models/stop')
def models_stop(request:Request):
    _model_admin(request)
    return model_manager.stop()

app.mount('/static',StaticFiles(directory=str(APP_ROOT/'frontend')),name='static')
@app.get('/')
def index():return FileResponse(APP_ROOT/'frontend'/'index.html',media_type='text/html')

@app.get('/en')
def index_en():return FileResponse(APP_ROOT/'frontend'/'index-en.html',media_type='text/html')
