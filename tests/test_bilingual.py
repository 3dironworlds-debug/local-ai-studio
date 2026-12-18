from fastapi.testclient import TestClient
from backend import main, agent, store
from pathlib import Path
import re

client=TestClient(main.app)

def test_locale_routes():
    for path,lang,direction,script in [('/','fa','rtl','app.js'),('/en','en','ltr','app-en.js')]:
        r=client.get(path)
        assert r.status_code==200
        assert f'lang="{lang}" dir="{direction}"' in r.text
        assert f'/static/{script}' in r.text
        assert client.get('/static/'+script).status_code==200

def test_locale_views_share_history():
    cid=client.post('/api/chats').json()['id']
    store.add_message(cid,'user','Mixed language متن')
    assert client.get(f'/api/chats/{cid}').json()['messages'][0]['content']=='Mixed language متن'
    assert client.get('/en').status_code==200
    assert client.get(f'/api/chats/{cid}').json()['messages'][0]['content']=='Mixed language متن'

def test_disconnected_model_localized(monkeypatch):
    monkeypatch.setattr(agent,'status',lambda:{'connected':False})
    monkeypatch.setattr(agent,'count_text',lambda t:(3,'estimated'))
    cid=store.new_chat()
    out=client.post(f'/api/chats/{cid}/send',json={'message':'Hello','language':'en'}).text
    assert 'Model server unavailable' in out
    out=client.post(f'/api/chats/{cid}/send',json={'message':'سلام','language':'fa'}).text
    assert 'اتصال به llama-server برقرار نیست' in out
    assert len(store.chat_messages(cid))==2

def test_invalid_locale():
    cid=store.new_chat()
    assert client.post(f'/api/chats/{cid}/send',json={'message':'Hello','language':'other'}).status_code==422

def test_summary_localized():
    p={'file_count':2,'source_path':'sample.zip','project_type':'Python','language_counts':{'Python':1},'important_files':[]}
    assert 'Extracted files: 2' in agent._verified_project_summary([p],'en')
    assert 'تعداد فایل‌های استخراج‌شده: 2' in agent._verified_project_summary([p],'fa')
