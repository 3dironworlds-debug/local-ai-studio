from __future__ import annotations
import json
import struct
from pathlib import Path
from fastapi.testclient import TestClient
import pytest
from backend import model_manager as mm, main


def _key(f,k,kind,value):
    data=k.encode();f.write(struct.pack('<Q',len(data)));f.write(data);f.write(struct.pack('<I',kind))
    if kind==8:
        v=value.encode();f.write(struct.pack('<Q',len(v)));f.write(v)
    elif kind==4:f.write(struct.pack('<I',value))
    else:raise AssertionError


def gguf(tmp_path,ctx=131072):
    p=tmp_path/'test.gguf'
    with p.open('wb') as f:
        f.write(b'GGUF'+struct.pack('<IQQ',3,0,4))
        _key(f,'general.architecture',8,'llama')
        _key(f,'llama.context_length',4,ctx)
        _key(f,'llama.block_count',4,32)
        _key(f,'llama.attention.head_count_kv',4,8)
        f.write(b'\0'*(1024*1024))
    return p


def test_gguf_metadata_and_kv(tmp_path):
    p=gguf(tmp_path)
    info=mm.inspect(str(p))
    assert info['format']=='gguf'
    assert info['declared_context']==131072
    assert info['architecture']=='llama'
    assert info['kv_32k_gib_estimate'] is None  # head dimension unknown
    assert mm._candidate_contexts(info,'safe',None)[0]==16384
    assert mm._candidate_contexts(info,'balanced',None)[0]==32768
    assert mm._candidate_contexts(info,'max',None)[0]==131072
    assert mm._candidate_contexts(info,'custom',65536)[0]==65536


def test_hf_metadata_and_shard_validation(tmp_path):
    folder=tmp_path/'coder';folder.mkdir()
    (folder/'config.json').write_text(json.dumps({'model_type':'gpt_oss','max_position_embeddings':131072,'num_hidden_layers':24,'num_attention_heads':24,'num_key_value_heads':8,'hidden_size':3072}))
    (folder/'model-00001-of-00002.safetensors').write_bytes(b'dummy')
    (folder/'model.safetensors.index.json').write_text(json.dumps({'weight_map':{'a':'model-00001-of-00002.safetensors','b':'model-00002-of-00002.safetensors'}}))
    with pytest.raises(ValueError,match='ناقص'):mm.inspect(str(folder))
    (folder/'model-00002-of-00002.safetensors').write_bytes(b'dummy')
    info=mm.inspect(str(folder))
    assert info['format']=='safetensors'
    assert info['declared_context']==131072
    assert info['kv_32k_gib_estimate'] is not None


def test_discovers_both_formats_and_skips_tmp(tmp_path):
    (tmp_path/'llama-server.exe').write_bytes(b'')
    p=gguf(tmp_path)
    (tmp_path/'unfinished.gguf.tmp').write_bytes(b'broken')
    m=tmp_path/'models'/'coder';m.mkdir(parents=True)
    (m/'config.json').write_text('{"model_type":"gpt_oss"}')
    (m/'model.safetensors').write_bytes(b'123')
    info=mm.discover(str(tmp_path))
    assert len(info['models'])==2
    assert str(p) in [i['path'] for i in info['models']]
    assert info['exe_path'].endswith('llama-server.exe')


def test_browser_confirmation_required(tmp_path,monkeypatch):
    client=TestClient(main.app)
    p=gguf(tmp_path)
    assert client.post('/api/models/inspect',json={'path':str(p)}).status_code==403
    header={'X-Local-Studio-Token':mm.TOKEN}
    got=client.post('/api/models/inspect',json={'path':str(p)},headers=header)
    assert got.status_code==200
    assert got.json()['declared_context']==131072
    assert client.post('/api/models/discover',json={'path':str(tmp_path)},headers=header).status_code==200


def test_no_untrusted_executable_and_no_shell(tmp_path):
    bad=tmp_path/'not-llama-server.exe';bad.write_text('fake')
    with pytest.raises(ValueError):mm.validate_exe(str(bad))


def test_safetensors_requires_environment_and_no_fake_vision(tmp_path,monkeypatch):
    folder=tmp_path/'a';folder.mkdir();(folder/'config.json').write_text('{"max_position_embeddings":8192}');(folder/'model.safetensors').write_bytes(b'dummy')
    monkeypatch.setattr(mm,'_health',lambda:False)
    with pytest.raises(ValueError,match='بینایی'):mm.launch(str(folder),vision=True)


def test_auto_context_estimate_bounded(monkeypatch):
    monkeypatch.setattr(mm,'gpu_info',lambda:{'ram_available_gib':22,'vram_free_mib':9500})
    meta={'declared_context':262144,'weights_gib':11.7,'kv_32k_gib_estimate':2.5,'format':'gguf'}
    options=mm._candidate_contexts(meta,'auto',None)
    assert options[0]<=262144
    assert options[-1]>=2048
    assert all(a>b for a,b in zip(options,options[1:]))


def test_text_only_hf_bridge_parses_nested_tool_arguments():
    from backend.hf_server import _recognize_tool,_format_messages
    tools=[{'type':'function','function':{'name':'list_files','parameters':{'type':'object'}}}]
    call=_recognize_tool('<tool_call>{"tool":"list_files","arguments":{"nested":{"a":1}}}</tool_call>',tools)
    assert call['function']['name']=='list_files'
    assert json.loads(call['function']['arguments'])['nested']['a']==1
    assert _recognize_tool('{"tool":"run_shell","arguments":{}}',tools) is None
    with pytest.raises(Exception):_format_messages([{'role':'user','content':[{'type':'image_url','image_url':{}}]}],tools)
