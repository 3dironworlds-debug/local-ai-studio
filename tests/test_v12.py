"""Regression tests for v1.2 intelligence, revisions, exports and model modes."""
from __future__ import annotations
import io
import json
import sqlite3
import zipfile
import pytest
from fastapi.testclient import TestClient
from backend import agent, intelligence, main, store, workspace

@pytest.fixture(autouse=True)
def temp_data(tmp_path,monkeypatch):
    monkeypatch.setattr(store,'DATA',tmp_path)
    monkeypatch.setattr(store,'DB',tmp_path/'studio.sqlite3')
    store.initialize()

def test_python_outline_has_precise_lines_and_does_not_execute(tmp_path):
    cid=store.new_chat()
    code='import pathlib\nclass Sample:\n    def test(self):\n        return 3\nasync def service():\n    pass\n'
    workspace.write_file(cid,'src/example.py',code)
    found=intelligence.outline(workspace.secure(cid,'src/example.py'),'src/example.py')
    assert [(s['line'],s['name']) for s in found['symbols']]==[(2,'Sample'),(3,'Sample.test'),(5,'service')]

def test_js_symbols_and_folder_map():
    cid=store.new_chat()
    workspace.write_file(cid,'ui/app.js','export function hello() {}\nclass Engine {}\nconst make = () => 3;')
    found=intelligence.outline(workspace.secure(cid,'ui/app.js'),'ui/app.js')
    assert {'hello','Engine','make'} <= {s['name'] for s in found['symbols']}
    stats=intelligence.project_map(workspace.root(cid),workspace.root(cid))
    assert stats['extensions'][0][0]=='.js'
    assert stats['top_folders'][0][0]=='ui'

def test_undo_restores_previous_bytes_and_search_index():
    cid=store.new_chat()
    workspace.write_file(cid,'a.py','def first():\n    pass')
    workspace.write_file(cid,'a.py','def second():\n    pass')
    assert store.search(cid,'second')
    revs=store.revisions(cid)
    assert len(revs)==2
    diff=workspace.revision_diff(cid)
    assert '-def first():' in diff['diff'] and '+def second():' in diff['diff']
    out=workspace.undo_edit(cid)
    assert out['restored']=='a.py'
    assert 'first' in workspace.read_file(cid,'a.py')['text']
    assert store.search(cid,'first')
    assert not store.search(cid,'second')
    workspace.undo_edit(cid)
    assert not workspace.secure(cid,'a.py').exists()
    assert store.search(cid,'first')==[]
    with pytest.raises(ValueError):workspace.undo_edit(cid)

def test_backups_are_not_in_export():
    cid=store.new_chat()
    workspace.write_file(cid,'output.txt','version one')
    workspace.write_file(cid,'output.txt','version two')
    z=workspace.make_zip(cid,'full.zip')
    with zipfile.ZipFile(workspace.secure(cid,z['path'])) as f:
        assert f.namelist()==['output.txt']
        assert f.read('output.txt')==b'version two'

def test_chat_rename_search_stats_and_exports():
    c=TestClient(main.app)
    cid=c.post('/api/chats').json()['id']
    assert c.patch(f'/api/chats/{cid}',json={'title':'پروژهٔ آزمایشی'}).json()['title']=='پروژهٔ آزمایشی'
    store.add_message(cid,'user','آیا یک برنامهٔ محلی است؟')
    store.add_message(cid,'assistant','بله محلی است',prompt_tokens=132,completion_tokens=12,token_source='usage',tool_trace=json.dumps([{'name':'list_files','ms':5}]))
    stat=c.get(f'/api/chats/{cid}/stats').json()
    assert stat['total_tokens']==144 and stat['recent_usage'][0]['tools']==1
    assert c.get(f'/api/chats/{cid}/messages/search',params={'q':'برنامه'}).json()['results'][0]['role']=='user'
    response=c.get(f'/api/chats/{cid}/history/export',params={'format':'md'})
    assert 'بله محلی است' in response.text and 'User' in response.text
    assert len(c.get(f'/api/chats/{cid}/history/export',params={'format':'json'}).json())==2
    assert c.get(f'/api/chats/{cid}/history/export',params={'format':'bad'}).status_code==400

def test_inspection_outline_map_diff_and_undo_endpoints():
    c=TestClient(main.app)
    cid=c.post('/api/chats').json()['id']
    workspace.write_file(cid,'src/x.py','class X:\n    pass')
    workspace.write_file(cid,'src/x.py','class Y:\n    pass')
    assert c.get(f'/api/chats/{cid}/outline',params={'path':'src/x.py'}).json()['symbols'][0]['name']=='Y'
    assert c.get(f'/api/chats/{cid}/map',params={'path':'src'}).json()['indexed_files']==1
    diff=c.get(f'/api/chats/{cid}/diff').json()
    assert '+class Y' in diff['diff']
    assert c.post(f'/api/chats/{cid}/undo').json()['restored']=='src/x.py'
    assert c.get(f'/api/chats/{cid}/outline',params={'path':'src/x.py'}).json()['symbols'][0]['name']=='X'
    assert c.get(f'/api/chats/{cid}/outline',params={'path':'../private'}).status_code==400

def test_quick_and_deep_modes_and_tool_trace(monkeypatch):
    cid=store.new_chat()
    monkeypatch.setattr(agent,'status',lambda:{'connected':True,'model':'dummy','context':32768})
    monkeypatch.setattr(agent,'count_text',lambda _: (9,'tokenize'))
    params=[]
    def fake_stream(payload):
        params.append(payload)
        if len(params)==1:
            yield 'inference_end',{'text':'','tool_calls':[{'id':'call_1','function':{'name':'list_files','arguments':'{}'}}], 'usage':{'prompt_tokens':110,'completion_tokens':20}}
        else:
            yield 'inference_end',{'text':'فهرست بررسی شد.','tool_calls':[],'usage':{'prompt_tokens':120,'completion_tokens':28}}
    monkeypatch.setattr(agent,'_inference_stream',fake_stream)
    events=''.join(agent.chat(cid,'فایل‌ها چیست؟',[],mode='quick'))
    assert 'event: done' in events and 'list_files' in events
    assert params[0]['max_tokens']==2048 and params[0]['temperature']==0.35
    trace=json.loads(store.chat_messages(cid)[-1]['tool_trace'])
    assert len(trace)==1 and trace[0]['name']=='list_files'
    params.clear()
    def second_stream(payload):
        params.append(payload)
        yield 'inference_end',{'text':'تمام شد','tool_calls':[],'usage':{'prompt_tokens':75,'completion_tokens':10}}
    monkeypatch.setattr(agent,'_inference_stream',second_stream)
    assert 'event: done' in ''.join(agent.chat(cid,'ادامه بده',[],mode='deep'))
    assert params[0]['max_tokens']==4096 and params[0]['temperature']==0.45

def test_model_cannot_undo_without_explicit_user_request():
    cid=store.new_chat()
    workspace.write_file(cid,'doc.txt','v1')
    workspace.write_file(cid,'doc.txt','v2')
    out=agent.dispatch(cid,'undo_last_edit',{},False,False)
    assert 'error' in out
    assert workspace.secure(cid,'doc.txt').read_text()=='v2'
    assert agent.dispatch(cid,'undo_last_edit',{},False,True)['restored']=='doc.txt'


def test_migrates_legacy_v11_database(tmp_path,monkeypatch):
    db=tmp_path/'legacy.sqlite3'
    with sqlite3.connect(db) as c:
        c.execute('CREATE TABLE messages(id INTEGER PRIMARY KEY AUTOINCREMENT, chat_id TEXT NOT NULL, role TEXT NOT NULL,content TEXT NOT NULL,attachments TEXT NOT NULL DEFAULT "[]",prompt_tokens INTEGER NOT NULL DEFAULT 0,completion_tokens INTEGER NOT NULL DEFAULT 0,token_source TEXT NOT NULL DEFAULT "",created REAL NOT NULL)')
        c.execute('INSERT INTO messages(chat_id,role,content,created) VALUES(?,?,?,?)',('abc','user','از قبل موجود بود',123.0))
    monkeypatch.setattr(store,'DB',db)
    store.initialize()
    with store.connect() as c:
        row=c.execute('SELECT content,tool_trace FROM messages').fetchone()
        assert row['content']=='از قبل موجود بود' and row['tool_trace']=='[]'
