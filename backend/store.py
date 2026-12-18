"""SQLite chat history, local memory, and file full-text search."""
from __future__ import annotations
import sqlite3
import time
import uuid
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
DATA = BASE / 'data'
DATA.mkdir(parents=True, exist_ok=True)
DB = DATA / 'studio.sqlite3'

def connect():
    cn = sqlite3.connect(DB, timeout=30)
    cn.row_factory = sqlite3.Row
    cn.execute('PRAGMA busy_timeout=30000')
    cn.execute('PRAGMA journal_mode=WAL')
    return cn

def initialize():
    with connect() as cn:
        cn.executescript('''
        CREATE TABLE IF NOT EXISTS chats(id TEXT PRIMARY KEY, title TEXT NOT NULL, created REAL NOT NULL, updated REAL NOT NULL);
        CREATE TABLE IF NOT EXISTS messages(id INTEGER PRIMARY KEY AUTOINCREMENT, chat_id TEXT NOT NULL, role TEXT NOT NULL,
             content TEXT NOT NULL, attachments TEXT NOT NULL DEFAULT '[]', prompt_tokens INTEGER NOT NULL DEFAULT 0,
             completion_tokens INTEGER NOT NULL DEFAULT 0, token_source TEXT NOT NULL DEFAULT '', created REAL NOT NULL);
        CREATE INDEX IF NOT EXISTS idx_messages_chat ON messages(chat_id, id);
        CREATE TABLE IF NOT EXISTS settings(key TEXT PRIMARY KEY, val TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS revisions(id INTEGER PRIMARY KEY AUTOINCREMENT, chat_id TEXT NOT NULL, path TEXT NOT NULL, backup TEXT NOT NULL, existed INTEGER NOT NULL, undone INTEGER NOT NULL DEFAULT 0, created REAL NOT NULL);
        CREATE INDEX IF NOT EXISTS idx_revisions_chat ON revisions(chat_id,id);
        CREATE VIRTUAL TABLE IF NOT EXISTS file_chunks USING fts5(chat_id UNINDEXED, path UNINDEXED,
             line UNINDEXED, content, tokenize='unicode61');
        CREATE VIRTUAL TABLE IF NOT EXISTS message_chunks USING fts5(chat_id UNINDEXED, message_id UNINDEXED,
             role UNINDEXED, content, tokenize='unicode61');
        ''')
        cols={r[1] for r in cn.execute('PRAGMA table_info(messages)')}
        if 'tool_trace' not in cols:
            cn.execute("ALTER TABLE messages ADD COLUMN tool_trace TEXT NOT NULL DEFAULT '[]'")
        if 'last_prompt_tokens' not in cols:
            cn.execute('ALTER TABLE messages ADD COLUMN last_prompt_tokens INTEGER NOT NULL DEFAULT 0')
        # One linear scan; avoid an O(N^2) migration for very long chat histories.
        indexed={int(row[0]) for row in cn.execute('SELECT DISTINCT message_id FROM message_chunks')}
        for m in cn.execute('SELECT id,chat_id,role,content FROM messages'):
            if m['id'] not in indexed:
                _insert_memory_segments(cn,m['chat_id'],m['id'],m['role'],m['content'])

def _insert_memory_segments(cn, cid, mid, role, content):
    # Slice multi-page messages for granular retrieval; raw history stays unchanged.
    for start in range(0, len(content), 2400):
        cn.execute('INSERT INTO message_chunks(chat_id,message_id,role,content) VALUES(?,?,?,?)',
                   (cid,mid,role,content[start:start+2400]))

def search_memory(cid, query, limit=5, before_id=None):
    import re
    words=re.findall(r'[^\W_]+',query,flags=re.UNICODE)
    stop={'این','آن','برای','های','چیست','چطور','چگونه','لطفا','بکن','پروژه','فایل','can','what','please','show','and','the','بود','است','یک','در','به','از','را'}
    words=[w for w in words if 2<len(w)<=80 and w.lower() not in stop][:8]
    if not words:return []
    expression=' OR '.join('"'+w.replace('"','')+'"' for w in words)
    with connect() as cn:
        query_sql='''SELECT message_id,role,snippet(message_chunks,3,'⟦','⟧',' … ',35) AS excerpt,
                          bm25(message_chunks) AS rank FROM message_chunks
            WHERE message_chunks MATCH ? AND chat_id=?'''
        params=[expression,cid]
        if before_id is not None:
            query_sql+=' AND CAST(message_id AS INTEGER) < ?';params.append(before_id)
        query_sql+=' ORDER BY rank LIMIT ?';params.append(max(1,min(limit,12)))
        return [dict(row) for row in cn.execute(query_sql,params)]

def context_library_stats(cid):
    ensure_chat(cid)
    with connect() as cn:
        files=cn.execute('''SELECT COUNT(*) AS chunks, COUNT(DISTINCT path) AS files,
                         COALESCE(SUM(LENGTH(content)),0) AS chars FROM file_chunks WHERE chat_id=?''',(cid,)).fetchone()
        history=cn.execute('''SELECT COUNT(*) AS chunks, COALESCE(SUM(LENGTH(content)),0) AS chars
                       FROM message_chunks WHERE chat_id=?''',(cid,)).fetchone()
    chars=int(files['chars'])+int(history['chars'])
    return {'indexed_files':int(files['files']),'file_chunks':int(files['chunks']),
            'history_chunks':int(history['chunks']),'indexed_characters':chars,
            'estimated_tokens':chars//3,'target_tokens':1000000,
            'mode':'disk_indexed_retrieval', 'native_context':False,
            'note':'Estimated searchable text on disk, NOT native model context. No strict 1M-token ingestion cap.'}

def new_chat():
    cid = uuid.uuid4().hex
    now = time.time()
    with connect() as cn:
        cn.execute('INSERT INTO chats VALUES(?,?,?,?)', (cid,'گفت‌وگوی جدید',now,now))
    (DATA / 'workspaces' / cid).mkdir(parents=True, exist_ok=True)
    return cid

def ensure_chat(cid):
    with connect() as cn:
        if cn.execute('SELECT 1 FROM chats WHERE id=?',(cid,)).fetchone() is None:
            raise KeyError('گفت‌وگو پیدا نشد')

def all_chats():
    with connect() as cn:
        return [dict(x) for x in cn.execute('SELECT * FROM chats ORDER BY updated DESC')]

def chat_messages(cid):
    ensure_chat(cid)
    with connect() as cn:
        return [dict(x) for x in cn.execute('SELECT * FROM messages WHERE chat_id=? ORDER BY id',(cid,))]

def add_message(cid, role, content, attachments='[]', prompt_tokens=0, completion_tokens=0, token_source='', tool_trace='[]', last_prompt_tokens=0):
    with connect() as cn:
        cur=cn.execute('INSERT INTO messages(chat_id,role,content,attachments,prompt_tokens,completion_tokens,token_source,created,tool_trace,last_prompt_tokens) VALUES(?,?,?,?,?,?,?,?,?,?)',
          (cid,role,content,attachments,prompt_tokens,completion_tokens,token_source,time.time(),tool_trace,last_prompt_tokens))
        _insert_memory_segments(cn,cid,cur.lastrowid,role,content)
        cn.execute('UPDATE chats SET updated=? WHERE id=?',(time.time(),cid))
        if role == 'user':
            r = cn.execute('SELECT COUNT(*) AS count FROM messages WHERE chat_id=? AND role=?',(cid,'user')).fetchone()
            if r['count'] == 1:
                cn.execute('UPDATE chats SET title=? WHERE id=?',(content.strip().split('\n')[0][:58] or 'فایل‌های ارسالی',cid))

def memory_get():
    with connect() as cn:
        r=cn.execute('SELECT val FROM settings WHERE key=?',('memory',)).fetchone()
        return r['val'] if r else ''

def memory_set(val):
    val=val.strip()[:2500]
    with connect() as cn:
        cn.execute('INSERT OR REPLACE INTO settings(key,val) VALUES(?,?)',('memory',val))
    return val

def index_segments(chat_id, path, segments):
    with connect() as cn:
        cn.execute('DELETE FROM file_chunks WHERE chat_id=? AND path=?',(chat_id,path))
        cn.executemany('INSERT INTO file_chunks(chat_id,path,line,content) VALUES(?,?,?,?)',
          ((chat_id,path,str(line),chunk) for line,chunk in segments))

def search(chat_id, query, limit=12):
    import re
    words=re.findall(r'[^\W_]+',query,flags=re.UNICODE)[:8]
    if not words:
        return []
    expression=' OR '.join('"'+w.replace('"','')+'"' for w in words if len(w)<=80)
    if not expression:
        return []
    with connect() as cn:
        rows=cn.execute('SELECT path,line,snippet(file_chunks,3,"⟦","⟧"," … ",16) AS excerpt, bm25(file_chunks) AS rank FROM file_chunks WHERE file_chunks MATCH ? AND chat_id=? ORDER BY rank LIMIT ?',
          (expression,chat_id,min(max(limit,1),30))).fetchall()
        return [dict(x) for x in rows]

def delete_chat(cid):
    ensure_chat(cid)
    with connect() as cn:
        cn.execute('DELETE FROM file_chunks WHERE chat_id=?',(cid,))
        cn.execute('DELETE FROM message_chunks WHERE chat_id=?',(cid,))
        cn.execute('DELETE FROM messages WHERE chat_id=?',(cid,))
        cn.execute('DELETE FROM revisions WHERE chat_id=?',(cid,))
        cn.execute('DELETE FROM chats WHERE id=?',(cid,))
    import shutil
    shutil.rmtree(DATA / 'workspaces' / cid, ignore_errors=True)
    shutil.rmtree(DATA / 'revisions' / cid, ignore_errors=True)


def rename_chat(cid,title):
    ensure_chat(cid)
    title=title.strip().replace('\n',' ')[:90]
    if not title:raise ValueError('عنوان خالی است')
    with connect() as cn:
        cn.execute('UPDATE chats SET title=?,updated=? WHERE id=?',(title,time.time(),cid))
    return title

def chat_stats(cid):
    ensure_chat(cid)
    with connect() as cn:
        row=cn.execute('SELECT COUNT(*) AS messages, SUM(CASE WHEN role="user" THEN 1 ELSE 0 END) AS turns, SUM(CASE WHEN role="assistant" THEN prompt_tokens ELSE 0 END) AS input_tokens, SUM(CASE WHEN role="assistant" THEN completion_tokens ELSE 0 END) AS output_tokens FROM messages WHERE chat_id=?',(cid,)).fetchone()
        usage=[dict(r) for r in cn.execute('SELECT created,prompt_tokens,completion_tokens,token_source,tool_trace FROM messages WHERE chat_id=? AND role="assistant" ORDER BY id DESC LIMIT 25',(cid,))]
    for u in usage:
        try:u['tools']=len(__import__('json').loads(u.pop('tool_trace')))
        except (ValueError,TypeError):u['tools']=0
    return {**{k:(v or 0) for k,v in dict(row).items()},'total_tokens':(row['input_tokens'] or 0)+(row['output_tokens'] or 0),'recent_usage':list(reversed(usage))}

def search_messages(cid,query,limit=30):
    ensure_chat(cid)
    query=query.strip()[:200]
    if not query:return []
    with connect() as cn:
        return [dict(r) for r in cn.execute('SELECT id,role,content,created FROM messages WHERE chat_id=? AND instr(lower(content),lower(?))>0 ORDER BY id DESC LIMIT ?',(cid,query,min(100,max(1,limit))))]

def add_revision(cid,path,backup,existed):
    with connect() as cn:
        cur=cn.execute('INSERT INTO revisions(chat_id,path,backup,existed,created) VALUES(?,?,?,?,?)',(cid,path,backup,int(existed),time.time()))
        return cur.lastrowid

def revisions(cid,limit=35):
    ensure_chat(cid)
    with connect() as cn:
        return [dict(r) for r in cn.execute('SELECT id,path,existed,undone,created FROM revisions WHERE chat_id=? ORDER BY id DESC LIMIT ?',(cid,min(100,max(1,limit))))]

def last_revision(cid,path=None):
    ensure_chat(cid)
    sql='SELECT * FROM revisions WHERE chat_id=? AND undone=0'
    params=[cid]
    if path is not None:sql+=' AND path=?';params.append(path)
    sql+=' ORDER BY id DESC LIMIT 1'
    with connect() as cn:
        r=cn.execute(sql,params).fetchone()
        return dict(r) if r else None

def mark_undone(cid,rev_id):
    with connect() as cn:
        cn.execute('UPDATE revisions SET undone=1 WHERE chat_id=? AND id=?',(cid,rev_id))
