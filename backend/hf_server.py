"""Opt-in, local-only Transformers inference bridge for safetensors folders.

Requires separate .venv-hf; no network downloads (local_files_only=True), no trust_remote_code.
Tool calling is best-effort text adaptation and is NOT native-function-calling parity.
"""
from __future__ import annotations
import argparse
import json
import os
import re
import time
import uuid
from pathlib import Path
from threading import Lock
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

app=FastAPI(docs_url=None,redoc_url=None)
MODEL=None;TOKENIZER=None;MAX_CTX=8192;MODEL_NAME='local-safetensors';LOAD_LOCK=Lock()


def setup(folder:str,ctx:int):
    global MODEL,TOKENIZER,MAX_CTX,MODEL_NAME
    from transformers import AutoModelForCausalLM,AutoTokenizer
    import torch
    directory=Path(folder).resolve()
    if not directory.is_dir() or not (directory/'config.json').is_file():raise RuntimeError('Invalid local model folder')
    MODEL_NAME=directory.name;MAX_CTX=ctx
    TOKENIZER=AutoTokenizer.from_pretrained(str(directory),local_files_only=True,trust_remote_code=False)
    # Respect currently available VRAM/RAM and leave headroom for Windows and the UI.
    try:
        import psutil
        free_ram=psutil.virtual_memory().available / 1024**3
    except ImportError:
        free_ram=18.0
    budgets={'cpu': f'{max(4, min(24, int(free_ram-3)))}GiB'}
    if torch.cuda.is_available():
        free_vram,_=torch.cuda.mem_get_info()
        gpu_gib=int(free_vram/1024**3 - 1.5)
        budgets[0]=f'{max(1,min(10,gpu_gib))}GiB'
    print('LOCAL AI STUDIO device budgets:', budgets, 'CUDA:',torch.cuda.is_available(),flush=True)
    offload=Path(__file__).resolve().parent.parent/'data'/'hf_offload'
    offload.mkdir(exist_ok=True,parents=True)
    MODEL=AutoModelForCausalLM.from_pretrained(str(directory),local_files_only=True,trust_remote_code=False,
                                                device_map='auto',dtype='auto',max_memory=budgets,
                                                offload_folder=str(offload),low_cpu_mem_usage=True)
    MODEL.eval()


@app.get('/health')
def health():return {'status':'ok' if MODEL is not None else 'loading'}

@app.get('/v1/models')
def models():return {'object':'list','data':[{'id':MODEL_NAME,'object':'model'}]}

@app.get('/props')
def props():return {'default_generation_settings':{'n_ctx':MAX_CTX},'model_path':MODEL_NAME}

class TokenReq(BaseModel):
    content:str
    add_special:bool=False

@app.post('/tokenize')
def tokenize(req:TokenReq):
    if TOKENIZER is None:raise HTTPException(503,'Model not loaded')
    ids=TOKENIZER(req.content,add_special_tokens=req.add_special).input_ids
    return {'tokens':ids}


def _tool_prompt(tools):
    if not tools:return ''
    entries=[{'name':t.get('function',{}).get('name'),'description':t.get('function',{}).get('description'),
              'parameters':t.get('function',{}).get('parameters')} for t in tools]
    return ('Tools you MAY invoke when needed. Respond ONLY with a JSON object '
            '{"tool":"NAME","arguments":{...}} to call exactly one tool; do not wrap in Markdown. '
            'Otherwise answer normally. Available tools: '+json.dumps(entries,ensure_ascii=False)[:14000])


def _format_messages(messages,tools):
    norm=[];instruction=_tool_prompt(tools)
    if instruction:norm.append({'role':'system','content':instruction})
    for m in messages:
        role=m.get('role','user');value=m.get('content')
        if isinstance(value,list):
            # This text-only adapter does NOT pretend to support images.
            if any(isinstance(p,dict) and p.get('type')!='text' for p in value):
                raise HTTPException(400,'Vision not supported by local Transformers bridge')
            value='\n'.join(x.get('text','') for x in value if isinstance(x,dict))
        if role=='tool':
            norm.append({'role':'user','content':'[Result from tool '+str(m.get('name'))+']\n'+str(value)[:15000]})
        elif role=='assistant':
            if m.get('tool_calls'):
                value=(value or '')+'\n'+json.dumps(m.get('tool_calls'),ensure_ascii=False)
            norm.append({'role':'assistant','content':value or ''})
        elif role in ('system','user'):
            norm.append({'role':role,'content':value or ''})
    return norm


def _recognize_tool(text,tools):
    if not tools:return None
    obj=None
    try:obj=json.loads(text.strip())
    except ValueError:
        if '<tool_call>' in text and '</tool_call>' in text:
            fragment=text.split('<tool_call>',1)[1].split('</tool_call>',1)[0].strip()
            try:obj=json.loads(fragment)
            except ValueError:pass
    if not isinstance(obj,dict):return None
    name=obj.get('tool') or obj.get('name')
    valid={t.get('function',{}).get('name') for t in tools}
    if name not in valid:return None
    arguments=obj.get('arguments',{})
    if not isinstance(arguments,dict):return None
    return {'id':'call_'+uuid.uuid4().hex[:10],'type':'function','function':{'name':name,'arguments':json.dumps(arguments,ensure_ascii=False)}}


@app.post('/v1/chat/completions')
def completion(req:dict):
    if MODEL is None:raise HTTPException(503,'Model is still loading')
    if not isinstance(req,dict):raise HTTPException(400,'Invalid JSON')
    import torch
    messages=_format_messages(req.get('messages',[]),req.get('tools',[]) if req.get('tool_choice')!='none' else [])
    if not messages:raise HTTPException(400,'No messages')
    try:
        rendered=TOKENIZER.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)
    except Exception:
        rendered='\n'.join(f"{m['role']}: {m['content']}" for m in messages)+'\nassistant:'
    inputs=TOKENIZER(rendered,return_tensors='pt')
    count=inputs['input_ids'].shape[1]
    desired=min(max(int(req.get('max_tokens',1024)),1),4096)
    if count+desired>MAX_CTX:
        raise HTTPException(400,f'Prompt + output exceeds configured context: {count}+{desired}>{MAX_CTX}')
    # Serialize requests; 12GB VRAM cannot run concurrent 27B generations safely.
    with LOAD_LOCK:
        device=MODEL.device
        inputs={k:v.to(device) for k,v in inputs.items()}
        with torch.inference_mode():
            output=MODEL.generate(**inputs,max_new_tokens=desired,do_sample=float(req.get('temperature',0.6))>0,
                temperature=max(0.01,float(req.get('temperature',0.6))),pad_token_id=TOKENIZER.eos_token_id)
        generated=output[0, count:]
        result=TOKENIZER.decode(generated,skip_special_tokens=True)
        used=int(generated.shape[0])
    use_tools=req.get('tools',[]) if req.get('tool_choice')!='none' else []
    call=_recognize_tool(result,use_tools)
    usage={'prompt_tokens':count,'completion_tokens':used,'total_tokens':count+used}
    ident='chatcmpl-'+uuid.uuid4().hex[:12]
    if not req.get('stream'):
        msg={'role':'assistant','content':None if call else result}
        if call:msg['tool_calls']=[call]
        return {'id':ident,'object':'chat.completion','model':MODEL_NAME,'choices':[{'index':0,'message':msg,'finish_reason':'tool_calls' if call else 'stop'}],'usage':usage}
    def iterator():
        first={'id':ident,'object':'chat.completion.chunk','model':MODEL_NAME,'choices':[{'index':0,'delta':{'role':'assistant'},'finish_reason':None}]}
        yield 'data: '+json.dumps(first,ensure_ascii=False)+'\n\n'
        if call:
            delta={'tool_calls':[{'index':0,**call}]}
        else:delta={'content':result}
        yield 'data: '+json.dumps({'id':ident,'object':'chat.completion.chunk','model':MODEL_NAME,'choices':[{'index':0,'delta':delta,'finish_reason':None}]},ensure_ascii=False)+'\n\n'
        yield 'data: '+json.dumps({'id':ident,'object':'chat.completion.chunk','model':MODEL_NAME,'choices':[{'index':0,'delta':{},'finish_reason':'tool_calls' if call else 'stop'}],'usage':usage},ensure_ascii=False)+'\n\n'
        yield 'data: [DONE]\n\n'
    return StreamingResponse(iterator(),media_type='text/event-stream')


if __name__=='__main__':
    import uvicorn
    parser=argparse.ArgumentParser();parser.add_argument('--model',required=True);parser.add_argument('--context',type=int,default=8192);parser.add_argument('--port',type=int,default=8080)
    args=parser.parse_args();setup(args.model,args.context)
    uvicorn.run(app,host='127.0.0.1',port=args.port,access_log=False)
