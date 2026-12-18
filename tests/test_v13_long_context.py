"""v1.3: indexed million-token workspace and model-specific opt-in multimodality."""
from __future__ import annotations
import io
import json
import pytest
from fastapi.testclient import TestClient
from backend import agent, main, store, workspace

@pytest.fixture(autouse=True)
def clean_db(tmp_path, monkeypatch):
    monkeypatch.setattr(store, 'DATA', tmp_path)
    monkeypatch.setattr(store, 'DB', tmp_path / 'test.sqlite3')
    store.initialize()

def test_large_file_can_retrieve_evidence_from_very_end():
    cid=store.new_chat()
    # 3.3M text characters ~= 1.1M heuristic tokens. Marker is past old 2MB limit.
    document=('legacy_report item analysis 0001\n' * 120000) + ' LASTNEEDLE777'
    assert len(document)>3000000
    workspace.write_file(cid,'small_start.txt','seed')
    dest=workspace.secure(cid,'large_source.txt')
    dest.write_text(document,encoding='utf-8')
    assert workspace.index_path(cid,dest)
    found=store.search(cid,'LASTNEEDLE777')
    assert found and found[0]['path']=='large_source.txt'
    stats=store.context_library_stats(cid)
    assert stats['estimated_tokens']>=1000000
    assert stats['mode']=='disk_indexed_retrieval'
    assert stats['native_context'] is False

def test_archived_turns_searchable_and_automatically_retrieved(monkeypatch):
    cid=store.new_chat()
    store.add_message(cid,'user','Project ASH-2017 uses a rare memorykeyterm module')
    for i in range(44):store.add_message(cid,'assistant',f'standard response {i}')
    old=store.search_memory(cid,'memorykeyterm')
    assert old and 'memorykeyterm' in old[0]['excerpt']
    monkeypatch.setattr(agent,'count_text',lambda _:(4,'tokenize'))
    monkeypatch.setattr(agent,'status',lambda:{'connected':True,'model':'dummy','context':8192})
    payloads=[]
    def fake(payload):
        payloads.append(payload)
        yield 'inference_end',{'text':'ASH-2017','tool_calls':[], 'usage':{'prompt_tokens':300,'completion_tokens':9}}
    monkeypatch.setattr(agent,'_inference_stream',fake)
    result=''.join(agent.chat(cid,'memorykeyterm چیست؟',[]))
    assert 'event: done' in result
    assert 'Relevant archived conversation excerpts' in payloads[0]['messages'][0]['content']
    assert 'ASH-2017' in payloads[0]['messages'][0]['content']
    assert agent.dispatch(cid,'search_chat_memory',{'query':'memorykeyterm'},False)['messages']

def test_context_endpoints_and_legacy_migration():
    cid=store.new_chat()
    store.add_message(cid,'user','پروژه کدبار_آبی را در نظر بگیر')
    app=TestClient(main.app)
    report=app.get(f'/api/chats/{cid}/context-library')
    assert report.status_code==200
    assert report.json()['target_tokens']==1000000
    assert report.json()['native_context'] is False
    assert report.json()['history_chunks']>=1
    hits=app.get(f'/api/chats/{cid}/memory/search',params={'q':'کدبار_آبی'}).json()['matches']
    # FTS unicode61 splits underscores, but the original message is still indexed.
    assert hits
    # Re-run database migration: no duplicate memory rows.
    before=store.context_library_stats(cid)['history_chunks']
    store.initialize()
    assert store.context_library_stats(cid)['history_chunks']==before

def test_vision_toggle_required_for_images(monkeypatch):
    cid=store.new_chat()
    path=workspace.secure(cid,'image.png')
    path.write_bytes(b'\x89PNG\r\n\x1a\nplaceholder')
    # Default off: reject rather than pretending to see image.
    result=''.join(agent.chat(cid,'What is in this image?',['image.png'],enable_vision=False))
    assert 'بینایی مدل' in result
    assert not store.chat_messages(cid)
    monkeypatch.setattr(agent,'status',lambda:{'connected':True,'model':'vision','context':8192})
    monkeypatch.setattr(agent,'count_text',lambda _:(3,'tokenize'))
    from backend import vision
    monkeypatch.setattr(vision,'multimodal_content',lambda c,t,p:[{'type':'text','text':t},{'type':'image_url','image_url':{'url':'data:image/png;base64,aGVsbG8='}}])
    captured=[]
    def fake_stream(payload):
        captured.append(payload)
        yield 'inference_end',{'text':'an image','tool_calls':[], 'usage':{'prompt_tokens':100,'completion_tokens':10}}
    monkeypatch.setattr(agent,'_inference_stream',fake_stream)
    result=''.join(agent.chat(cid,'What is it?',['image.png'],enable_vision=True))
    assert 'event: done' in result
    assert isinstance(captured[0]['messages'][-1]['content'],list)
    assert captured[0]['messages'][-1]['content'][1]['type']=='image_url'
