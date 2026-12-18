import io
import json
import zipfile
import pytest
from fastapi.testclient import TestClient
from backend import agent, main, store, workspace

@pytest.fixture(autouse=True)
def temp_data(tmp_path,monkeypatch):
    monkeypatch.setattr(store,'DATA',tmp_path)
    monkeypatch.setattr(store,'DB',tmp_path/'test.sqlite3')
    store.initialize()

def test_project_index_and_limited_reads():
    cid=store.new_chat()
    name='source.py'
    workspace.write_file(cid,name,'def alpha():\n    return "best answer"\n')
    results=store.search(cid,'alpha')
    assert results and results[0]['path']==name
    view=workspace.read_file(cid,name,2,1)
    assert view['start']==2 and 'best answer' in view['text']
    assert 'def alpha' not in view['text']

def test_no_outside_file_access():
    cid=store.new_chat()
    for path in ['../../secret.txt','/etc/passwd','C:/windows/system.ini','../a.zip']:
        with pytest.raises(ValueError):workspace.secure(cid,path)

def test_zip_safe_upload_and_index():
    cid=store.new_chat()
    data=io.BytesIO()
    with zipfile.ZipFile(data,'w') as z:
        z.writestr('src/main.py','print("artificial-intelligence")')
        z.writestr('README.md','hello local')
    result=workspace.save_upload(cid,'project.zip',io.BytesIO(data.getvalue()))
    assert result['indexed_files']==2
    assert any(x['path'].endswith('src/main.py') for x in store.search(cid,'artificial'))

def test_zip_slip_blocked():
    cid=store.new_chat()
    data=io.BytesIO()
    with zipfile.ZipFile(data,'w') as z:z.writestr('../../outside.txt','NO')
    with pytest.raises(ValueError):workspace.save_upload(cid,'bad.zip',io.BytesIO(data.getvalue()))
    assert not (store.DATA/'outside.txt').exists()

def test_create_zip_download_and_memory():
    cid=store.new_chat()
    workspace.write_file(cid,'answer.txt','پاسخ')
    result=workspace.make_zip(cid,'answer.zip',['answer.txt'])
    assert workspace.secure(cid,result['path']).exists()
    with zipfile.ZipFile(workspace.secure(cid,result['path'])) as z:
        assert z.read('answer.txt').decode('utf-8')=='پاسخ'
    assert store.memory_set('همیشه به فارسی پاسخ بده')==store.memory_get()

def test_endpoints_and_tool_turn(monkeypatch):
    client=TestClient(main.app)
    cid=client.post('/api/chats').json()['id']
    assert client.post(f'/api/chats/{cid}/upload',files={'file':('sample.py',b'print(5)')}).status_code==200
    assert client.get(f'/api/chats/{cid}/files').json()['files']
    monkeypatch.setattr(agent,'status',lambda:{'connected':True,'model':'dummy','context':32768})
    monkeypatch.setattr(agent,'count_text',lambda text:(5,'tokenize'))
    called=[]
    def fake_stream(payload):
        called.append(payload)
        if len(called)==1:
            yield 'inference_end',{'text':'','usage':{'prompt_tokens':100,'completion_tokens':30},'tool_calls':[
              {'id':'call1','type':'function','function':{'name':'read_file','arguments':json.dumps({'path':workspace.file_list(cid)[0]['path'],'start_line':1,'max_lines':5})}}]}
        else:
            yield 'delta',{'text':'این فایل حاوی print است.'}
            yield 'inference_end',{'text':'این فایل حاوی print است.','tool_calls':[],'usage':{'prompt_tokens':140,'completion_tokens':15}}
    monkeypatch.setattr(agent,'_inference_stream',fake_stream)
    r=client.post(f'/api/chats/{cid}/send',json={'message':'فایل را بخوان'})
    assert r.status_code==200
    assert 'event: tool' in r.text and 'event: done' in r.text
    assert '"total_tokens": 285' in r.text
    msgs=client.get(f'/api/chats/{cid}').json()['messages']
    assert len(msgs)==2 and msgs[1]['completion_tokens']==45
    assert client.get('/api/status').json()['connected']
    assert client.get(f'/api/chats/{cid}/download',params={'path':'../secret'}).status_code==400


def _project_zip():
    payload=io.BytesIO()
    with zipfile.ZipFile(payload,'w') as z:
        z.writestr('Example/README.md','# Sunrise Project\nA local Python web assistant using FastAPI and JS.')
        z.writestr('Example/requirements.txt','fastapi==0.117\nrequests>=2')
        z.writestr('Example/backend/main.py','from fastapi import FastAPI\napp=FastAPI()')
        z.writestr('Example/frontend/index.html','<h1>Project front end</h1>')
        z.writestr('Example/frontend/app.js','console.log("hi");')
        z.writestr('Example/frontend/style.css','body{color:blue}')
    return payload.getvalue()


def test_zip_direct_read_returns_manifest_and_verifiable_excerpts():
    cid=store.new_chat()
    u=workspace.save_upload(cid,'Sunrise.zip',io.BytesIO(_project_zip()))
    overview=workspace.inspect_project(cid,u['path'])
    assert overview['file_count']==6
    assert overview['archive_extracted']
    assert 'Example/backend/main.py' in '\n'.join(overview['manifest'])
    assert any('Sunrise Project' in item['excerpt'] for item in overview['important_files'])
    page=workspace.read_file(cid,u['path'],1,120)
    assert 'ZIP archive' in page['text']
    assert 'Example/frontend/app.js' in page['text']
    assert 'Sunrise Project' in page['text']


def test_legacy_unpacked_name_is_still_inspectable():
    cid=store.new_chat()
    up=workspace.save_upload(cid,'Sunrise.zip',io.BytesIO(_project_zip()))
    newer=workspace.secure(cid,up['path'])
    root=workspace.root(cid)
    current=root/'unpacked'/newer.stem
    old=root/'unpacked'/(newer.stem.split('_',1)[0]+'_'+newer.stem)
    current.rename(old)
    assert workspace.inspect_project(cid,up['path'])['file_count']==6


def test_attached_zip_is_analyzed_before_model_and_provisional_generic_text_suppressed(monkeypatch):
    client=TestClient(main.app)
    cid=client.post('/api/chats').json()['id']
    up=client.post(f'/api/chats/{cid}/upload',files={'file':('Sunrise.zip',_project_zip())}).json()
    monkeypatch.setattr(agent,'status',lambda:{'connected':True,'model':'dummy','context':32768})
    monkeypatch.setattr(agent,'count_text',lambda text:(12,'tokenize'))
    payloads=[]
    def fake_stream(payload):
        import copy
        payloads.append(copy.deepcopy(payload))
        if len(payloads)==1:
            # Reproduce reported failure: irrelevant generic content precedes tools.
            yield 'delta',{'text':'بله، کدنویسی بلدم. چه پروژه‌ای مد نظرتان است؟'}
            yield 'inference_end',{'text':'بله، کدنویسی بلدم. چه پروژه‌ای مد نظرتان است؟',
                'usage':{'prompt_tokens':300,'completion_tokens':45},
                'tool_calls':[{'id':'call_3','type':'function','function':{'name':'read_file',
                    'arguments':json.dumps({'path':up['path'],'start_line':1,'max_lines':90})}}]}
        else:
            assert any(m['role']=='tool' and 'Sunrise Project' in m['content'] for m in payload['messages'])
            yield 'delta',{'text':'این پروژه یک دستیار تحت وب FastAPI با JavaScript است.'}
            yield 'inference_end',{'text':'این پروژه یک دستیار تحت وب FastAPI با JavaScript است.',
                'tool_calls':[],'usage':{'prompt_tokens':350,'completion_tokens':80}}
    monkeypatch.setattr(agent,'_inference_stream',fake_stream)
    r=client.post(f'/api/chats/{cid}/send',json={'message':'این ZIP چه پروژه‌ای است؟','attachments':[up['path']]})
    assert r.status_code==200
    assert 'event: done' in r.text
    assert 'event: tool' in r.text
    assert 'inspect_project' in r.text
    assert 'بله، کدنویسی بلدم.' not in r.text
    assert 'FastAPI' in r.text
    prompt=payloads[0]['messages'][-1]['content']
    assert 'Python preflight:' in prompt
    assert 'Sunrise Project' in prompt
    assert up['path'] in prompt
    replies=client.get(f'/api/chats/{cid}').json()['messages']
    assert 'بله، کدنویسی بلدم.' not in replies[-1]['content']


def test_followup_about_zip_recovers_last_attachment(monkeypatch):
    cid=store.new_chat()
    up=workspace.save_upload(cid,'Sunrise.zip',io.BytesIO(_project_zip()))
    store.add_message(cid,'user','فایل را فرستادم',json.dumps([up['path']]))
    monkeypatch.setattr(agent,'status',lambda:{'connected':True,'model':'dummy','context':32768})
    monkeypatch.setattr(agent,'count_text',lambda text:(6,'tokenize'))
    found=[]
    def fake_stream(payload):
        found.append(payload['messages'][-1]['content'])
        yield 'inference_end',{'text':'این پروژه از FastAPI استفاده می‌کند.','tool_calls':[],
            'usage':{'prompt_tokens':400,'completion_tokens':30}}
    monkeypatch.setattr(agent,'_inference_stream',fake_stream)
    events=''.join(agent.chat(cid,'زیپ را بررسی کن، چه پروژه‌ای است؟',[]))
    assert 'event: done' in events
    assert 'Sunrise Project' in found[0]


def test_inspection_api_works_without_model_connection():
    client=TestClient(main.app)
    cid=client.post('/api/chats').json()['id']
    up=client.post(f'/api/chats/{cid}/upload',files={'file':('Sunrise.zip',_project_zip())}).json()
    overview=client.get(f'/api/chats/{cid}/inspect',params={'path':up['path']})
    assert overview.status_code==200
    assert overview.json()['file_count']==6
    assert 'FastAPI' in str(overview.json()['important_files'])
    assert client.get(f'/api/chats/{cid}/inspect',params={'path':'../../secret'}).status_code==400


def test_verifiable_fallback_when_model_ignores_real_zip_data(monkeypatch):
    cid=store.new_chat()
    up=workspace.save_upload(cid,'Sunrise.zip',io.BytesIO(_project_zip()))
    monkeypatch.setattr(agent,'status',lambda:{'connected':True,'model':'dummy','context':32768})
    monkeypatch.setattr(agent,'count_text',lambda text:(8,'tokenize'))
    def generic_stream(payload):
        yield 'delta',{'text':'سلام، من خوبم! در چه زبانی می‌توانم کمک کنم؟'}
        yield 'inference_end',{'text':'سلام، من خوبم! در چه زبانی می‌توانم کمک کنم؟',
            'tool_calls':[],'usage':{'prompt_tokens':500,'completion_tokens':40}}
    monkeypatch.setattr(agent,'_inference_stream',generic_stream)
    events=''.join(agent.chat(cid,'این چه پروژه‌ای است؟',[up['path']]))
    assert 'بررسی واقعی ZIP:' in events
    assert 'Sunrise Project' in events
    assert 'تعداد فایل‌های استخراج‌شده: 6' in events
    assert 'در چه زبانی می‌توانم کمک کنم' not in events
