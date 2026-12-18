"""Restricted per-chat file operations and low-token, indexed project inspection."""
from __future__ import annotations
import csv
import difflib
import io
import os
import re
import shutil
import stat
import subprocess
import sys
import time
import uuid
import zipfile
from pathlib import Path
from urllib.parse import quote
from . import store

MAX_UPLOAD = 50 * 1024 * 1024
MAX_EXTRACT_BYTES = 200 * 1024 * 1024
MAX_MEMBERS = 1500
MAX_INDEX_BYTES = 12 * 1024 * 1024
MAX_WRITE_BYTES = 256 * 1024
TEXT_EXT = {'.txt','.md','.markdown','.py','.js','.jsx','.ts','.tsx','.html','.htm','.css','.json','.jsonl','.xml','.yaml','.yml','.toml','.ini','.cfg','.conf','.properties','.env','.bat','.cmd','.ps1','.sh','.lua','.c','.cpp','.h','.hpp','.cs','.java','.go','.rs','.sql','.csv','.tsv','.log','.svg','.vue','.svelte','.gitignore','.gradle','.kt','.swift','.php','.rb','.ipynb','.rst','.tex'}
DOC_EXT = {'.pdf','.docx','.xlsx','.xlsm','.pptx'}
SKIP_PARTS = {'.git','node_modules','__pycache__','.venv','venv','.next','dist','build','.idea','.vs','.cache'}

def root(cid):
    store.ensure_chat(cid)
    d=store.DATA / 'workspaces' / cid
    d.mkdir(parents=True,exist_ok=True)
    return d

def secure(cid, relative):
    if not isinstance(relative,str) or '\x00' in relative or '\\' in relative or ':' in relative:
        raise ValueError('مسیر فایل نامعتبر است')
    base=root(cid).resolve()
    p=(base / relative).resolve()
    if not p.is_relative_to(base):
        raise ValueError('دسترسی خارج از پوشهٔ گفت‌وگو ممنوع است')
    return p

def safe_basename(name):
    name=Path(str(name).replace('\\','/')).name
    name=re.sub(r'[<>:"/\\|?*\x00-\x1f]', '_', name).strip('. ')
    return name[:125] or 'file'

def iter_project_files(directory):
    """Pruned iterator: never descend into node_modules/.git/.venv, even in huge archives."""
    for folder,dirs,files in os.walk(directory,topdown=True,followlinks=False):
        dirs[:]=sorted(name for name in dirs if name not in SKIP_PARTS and not (Path(folder)/name).is_symlink())
        for name in sorted(files):
            p=Path(folder)/name
            if not p.is_symlink() and p.is_file():yield p

def file_list(cid, limit=500):
    base=root(cid)
    items=[]
    for p in iter_project_files(base):
        r=p.relative_to(base).as_posix()
        if r.startswith('exports/'):
            continue
        items.append({'path':r,'bytes':p.stat().st_size})
        if len(items)>=limit:
            break
    return sorted(items,key=lambda x:x['path'])

def extract_text(p):
    ext=p.suffix.lower()
    if ext in TEXT_EXT or p.name.lower() in {'dockerfile','makefile','readme','license'}:
        raw=p.read_bytes()[:MAX_INDEX_BYTES]
        if b'\x00' in raw[:2048] and not (raw.startswith(b'\xff\xfe') or raw.startswith(b'\xfe\xff')):
            return '[Binary file: text extraction unavailable]'
        for encoding in ('utf-8-sig','utf-16','cp1256','cp1252'):
            try:
                return raw.decode(encoding)
            except (UnicodeDecodeError, UnicodeError):
                pass
        return raw.decode('utf-8',errors='replace')
    if ext == '.pdf':
        from pypdf import PdfReader
        reader=PdfReader(str(p))
        return '\n'.join(f'--- Page {i+1} ---\n{page.extract_text() or ""}' for i,page in enumerate(reader.pages[:150]))[:MAX_INDEX_BYTES]
    if ext == '.docx':
        from docx import Document
        d=Document(str(p))
        paras=[x.text for x in d.paragraphs]
        for table in d.tables:
            for row in table.rows:
                paras.append(' | '.join(c.text for c in row.cells))
        return '\n'.join(paras)[:MAX_INDEX_BYTES]
    if ext in ('.xlsx','.xlsm'):
        from openpyxl import load_workbook
        wb=load_workbook(str(p),read_only=True,data_only=True)
        lines=[]
        for sheet in wb:
            lines.append(f'--- Sheet: {sheet.title} ---')
            for row in sheet.iter_rows(max_row=min(sheet.max_row or 0,5000),max_col=min(sheet.max_column or 0,60),values_only=True):
                lines.append(' | '.join(str(c) if c is not None else '' for c in row))
                if sum(map(len,lines)) > MAX_INDEX_BYTES: break
        wb.close()
        return '\n'.join(lines)[:MAX_INDEX_BYTES]
    if ext == '.pptx':
        from pptx import Presentation
        prs=Presentation(str(p))
        lines=[]
        for i,slide in enumerate(prs.slides):
            lines.append(f'--- Slide {i+1} ---')
            for shape in slide.shapes:
                if shape.has_text_frame: lines.append(shape.text)
        return '\n'.join(lines)[:MAX_INDEX_BYTES]
    return '[This file type is stored but automatic text extraction is not available]'

def index_path(cid,p):
    base=root(cid)
    if not p.is_file() or p.is_symlink() or any(part in SKIP_PARTS for part in p.relative_to(base).parts):return False
    rel=p.relative_to(base).as_posix()
    if rel.startswith('exports/') or p.suffix.lower() == '.zip':return False
    if p.suffix.lower() not in TEXT_EXT|DOC_EXT and p.name.lower() not in {'dockerfile','makefile','readme','license'}:return False
    try:
        text=extract_text(p)
        segments=[]
        lines=text.splitlines()
        batch=[]; n=0; first=1
        for i,line in enumerate(lines,1):
            batch.append(line[:1600]); n+=len(line)
            if len(batch)>=60 or n>=4800:
                segments.append((first,'\n'.join(batch)));batch=[];n=0;first=i+1
        if batch:segments.append((first,'\n'.join(batch)))
        store.index_segments(cid,rel,segments[:3000])
        return True
    except Exception as ex:
        store.index_segments(cid,rel,[(1,f'[Extraction failed: {type(ex).__name__}: {ex}]')])
        return False

def extract_zip(cid, zpath, outdir):
    total=0
    with zipfile.ZipFile(zpath) as zf:
        infolist=zf.infolist()
        if len(infolist)>MAX_MEMBERS:
            raise ValueError(f'ZIP بیش از {MAX_MEMBERS} ورودی دارد')
        for item in infolist:
            name=item.filename.replace('\\','/')
            if name.startswith('/') or re.match(r'^[A-Za-z]:', name) or '..' in Path(name).parts or '\x00' in name:
                raise ValueError('ZIP حاوی مسیر ناامن است')
            mode=(item.external_attr >> 16)
            if stat.S_ISLNK(mode):
                raise ValueError('ZIP دارای symbolic link است')
            total+=item.file_size
            if total>MAX_EXTRACT_BYTES or (item.file_size>50_000_000):
                raise ValueError('ZIP بیش از حد مجاز باز می‌شود')
            if item.compress_size and item.file_size/item.compress_size>250:
                raise ValueError('ZIP نسبت فشرده‌سازی مشکوک دارد')
        for item in infolist:
            name=item.filename.replace('\\','/')
            if not name or item.is_dir():continue
            dest=(outdir/name).resolve()
            if not dest.is_relative_to(outdir.resolve()):raise ValueError('مسیر ناامن')
            if any(part in SKIP_PARTS for part in Path(name).parts):continue
            dest.parent.mkdir(parents=True,exist_ok=True)
            with zf.open(item) as src, dest.open('wb') as dst:
                shutil.copyfileobj(src,dst,1024*1024)
    return total

def save_upload(cid, filename, fileobj):
    base=root(cid)
    clean=safe_basename(filename)
    prefix=uuid.uuid4().hex[:8]
    dest=base/'uploads'/(prefix+'_'+clean)
    dest.parent.mkdir(parents=True,exist_ok=True)
    size=0
    try:
        with dest.open('wb') as f:
            while True:
                chunk=fileobj.read(1024*1024)
                if not chunk:break
                size+=len(chunk)
                if size>MAX_UPLOAD:raise ValueError('حجم فایل بیش از ۵۰ مگابایت است')
                f.write(chunk)
        extracted=[]
        if dest.suffix.lower()=='.zip':
            into=base/'unpacked'/dest.stem
            into.mkdir(parents=True,exist_ok=True)
            try:
                extract_zip(cid,dest,into)
                for p in into.rglob('*'):
                    if p.is_file() and not p.is_symlink():
                        if index_path(cid,p):extracted.append(p.relative_to(base).as_posix())
            except Exception:
                shutil.rmtree(into,ignore_errors=True)
                raise
        else:
            if index_path(cid,dest):extracted.append(dest.relative_to(base).as_posix())
        return {'filename':clean,'path':dest.relative_to(base).as_posix(),'bytes':size,
                'indexed_files':len(extracted),'samples':extracted[:12],
                'extracted_count':len(extracted)}
    except Exception:
        dest.unlink(missing_ok=True)
        raise

def read_file(cid,path,start_line=1,max_lines=90):
    p=secure(cid,path)
    if not p.is_file():raise ValueError('فایل وجود ندارد')
    start=max(1,int(start_line)); size=min(max(1,int(max_lines)),150)
    if p.suffix.lower()=='.zip':
        overview=inspect_project(cid,path,preview_chars=5500,manifest_limit=65)
        overview_text=(
            'ZIP archive. Read the extracted paths below, not the ZIP bytes.\n'
            + 'Project type: '+str(overview.get('project_type','unknown'))+'\n'
            + 'Extracted root: '+str(overview.get('extracted_root','not available'))+'\n'
            + 'Entries:\n'+'\n'.join(overview.get('manifest',[]))+'\n'
            + 'Important files:\n'+'\n'.join(
                f'{item["path"]}: {item["excerpt"]}'
                for item in overview.get('important_files',[]) )
        )
        txt=overview_text
    else:
        txt=extract_text(p)
    lines=txt.splitlines()
    chunk='\n'.join(f'{i+1}: {lines[i]}' for i in range(start-1,min(start-1+size,len(lines))))
    return {'path':path,'start':start,'end':min(start-1+size,len(lines)),'total_lines':len(lines),
           'text':chunk[:14500]}

def _snapshot(cid,path,p):
    """Save pre-edit bytes OUTSIDE the workspace and track a reversible revision."""
    existed=p.is_file()
    if p.exists() and (not p.is_file() or p.is_symlink()):raise ValueError('Only regular files can be edited')
    prior=p.read_bytes() if existed else b''
    if len(prior)>4*1024*1024:raise ValueError('Original file too large for safe versioned edit')
    revision_dir=store.DATA/'revisions'/cid
    revision_dir.mkdir(parents=True,exist_ok=True)
    backup=revision_dir/(uuid.uuid4().hex+'.bak')
    backup.write_bytes(prior)
    return store.add_revision(cid,path,backup.name,existed)

def write_file(cid,path,content):
    if not path or path.strip() in {'.','/'}:raise ValueError('نام فایل لازم است')
    p=secure(cid,path)
    if p.suffix.lower() in {'.exe','.dll','.bat','.cmd','.ps1','.sh','.com','.scr'}:
        raise ValueError('ساخت فایل اجرایی یا اسکریپت پوسته از طریق ابزار غیرفعال است')
    data=content.encode('utf-8')
    if len(data)>MAX_WRITE_BYTES:raise ValueError('محتوای فایل بیش از حد مجاز است')
    p.parent.mkdir(parents=True,exist_ok=True)
    rev=_snapshot(cid,path,p)
    tmp=p.with_name(p.name+'.'+uuid.uuid4().hex[:8]+'.tmp')
    try:
        tmp.write_bytes(data)
        os.replace(tmp,p)
    finally:tmp.unlink(missing_ok=True)
    index_path(cid,p)
    return {'path':path,'bytes':len(data),'revision_id':rev,'download':download_url(cid,path)}

def undo_edit(cid,path=None):
    if path is not None:secure(cid,path)
    revision=store.last_revision(cid,path)
    if not revision:raise ValueError('No earlier edit to undo')
    target=secure(cid,revision['path'])
    backup=(store.DATA/'revisions'/cid/revision['backup']).resolve()
    if not backup.is_relative_to((store.DATA/'revisions'/cid).resolve()) or not backup.is_file():
        raise ValueError('Revision backup not found')
    if revision['existed']:
        target.parent.mkdir(parents=True,exist_ok=True)
        tmp=target.with_name(target.name+'.'+uuid.uuid4().hex[:8]+'.tmp')
        try:tmp.write_bytes(backup.read_bytes());os.replace(tmp,target)
        finally:tmp.unlink(missing_ok=True)
        index_path(cid,target)
    else:
        target.unlink(missing_ok=True)
        store.index_segments(cid,revision['path'],[])
    store.mark_undone(cid,revision['id'])
    return {'restored':revision['path'],'revision_id':revision['id'],'previously_existed':bool(revision['existed'])}

def revision_diff(cid,rev_id=None):
    if rev_id is None:rev=store.last_revision(cid)
    else:
        with store.connect() as cn:
            record=cn.execute('SELECT * FROM revisions WHERE chat_id=? AND id=?',(cid,int(rev_id))).fetchone()
            rev=dict(record) if record else None
    if not rev:raise ValueError('No revision found')
    source=secure(cid,rev['path'])
    backup=(store.DATA/'revisions'/cid/rev['backup']).resolve()
    if not backup.is_relative_to((store.DATA/'revisions'/cid).resolve()) or not backup.is_file():raise ValueError('Backup missing')
    prior=backup.read_bytes().decode('utf-8','replace').splitlines(keepends=True)
    current=source.read_text('utf-8',errors='replace').splitlines(keepends=True) if source.is_file() else []
    diff=''.join(list(difflib.unified_diff(prior,current,fromfile='before/'+rev['path'],tofile='after/'+rev['path'],n=3))[:500])
    return {'revision_id':rev['id'],'path':rev['path'],'undone':bool(rev['undone']),'diff':diff[:30000],'truncated':len(diff)>30000}

def replace_text(cid,path,old,new):
    p=secure(cid,path)
    if not p.is_file():raise ValueError('فایل وجود ندارد')
    content=p.read_text('utf-8')
    count=content.count(old) if old else 0
    if not count:raise ValueError('متن موردنظر در فایل پیدا نشد')
    if count>30:raise ValueError('متن بیش از ۳۰ بار تکرار شده؛ متن دقیق‌تری بدهید')
    return write_file(cid,path,content.replace(old,new)),count

def download_url(cid,path):
    return f'/api/chats/{cid}/download?path='+quote(path,safe='')

def make_zip(cid,name='result.zip',paths=None):
    base=root(cid)
    safe=safe_basename(name)
    if not safe.lower().endswith('.zip'):safe+='.zip'
    export=base/'exports'/safe
    export.parent.mkdir(exist_ok=True)
    if paths is None or not paths: paths=['.']
    selected=[]
    for path in paths[:100]:
        p=secure(cid,path)
        if not p.exists():raise ValueError(f'مسیر وجود ندارد: {path}')
        if p.is_file():selected.append(p)
        else:selected.extend(x for x in p.rglob('*') if x.is_file() and not x.is_symlink())
    unique={p.resolve() for p in selected if p.resolve()!=export.resolve() and
         not p.resolve().is_relative_to((base/'exports').resolve())}
    if len(unique)>MAX_MEMBERS:raise ValueError('تعداد فایل‌های ZIP بیش از حد مجاز است')
    if sum(x.stat().st_size for x in unique)>MAX_EXTRACT_BYTES:raise ValueError('حجم خروجی ZIP بیش از حد مجاز است')
    with zipfile.ZipFile(export,'w',zipfile.ZIP_DEFLATED,compresslevel=5) as zf:
        for p in sorted(unique):zf.write(p,p.relative_to(base).as_posix())
    return {'path':export.relative_to(base).as_posix(),'files':len(unique),'bytes':export.stat().st_size,
        'download':download_url(cid,export.relative_to(base).as_posix())}

def run_python(cid,code):
    """Explicit opt-in. -I isolates Python imports, NOT the operating system or filesystem!"""
    if len(code)>12000:raise ValueError('کد بیش از حد مجاز است')
    base=root(cid)
    script=base/('_tool_'+uuid.uuid4().hex[:10]+'.py')
    script.write_text(code,encoding='utf-8')
    try:
        result=subprocess.run([sys.executable,'-I','-B',str(script)],cwd=base,capture_output=True,
                  text=True,timeout=12,encoding='utf-8',errors='replace',stdin=subprocess.DEVNULL)
        return {'exit_code':result.returncode,'stdout':result.stdout[:6000],
                'stderr':result.stderr[:3000]}
    except subprocess.TimeoutExpired:
        return {'error':'کد پایتون پس از ۱۲ ثانیه متوقف شد'}
    finally:
        script.unlink(missing_ok=True)


# v1.1: Deterministic project discovery. This executes in Python before asking
# the language model to classify an uploaded archive, so model tool selection is
# not the only way for it to discover the extracted files.
_PROJECT_EXTENSIONS = {
    '.py':'Python', '.js':'JavaScript', '.jsx':'JavaScript', '.ts':'TypeScript',
    '.tsx':'TypeScript', '.html':'HTML', '.css':'CSS', '.scss':'CSS',
    '.json':'JSON', '.cs':'C#', '.lua':'Lua', '.cpp':'C++', '.c':'C',
    '.go':'Go', '.rs':'Rust', '.java':'Java', '.php':'PHP', '.sql':'SQL',
}
_IMPORTANT_NAMES = {
    'readme.md':100, 'readme.txt':95, 'readme.fa.md':96, 'readme_fa.md':99,
    'package.json':95, 'pyproject.toml':94, 'requirements.txt':92,
    'cargo.toml':92, 'pom.xml':90, 'go.mod':90, 'setup.py':88,
    'manage.py':83, 'vite.config.js':82, 'angular.json':80,
    'dockerfile':70, 'index.html':72, 'main.py':76,
    'app.py':70, 'server.py':71, 'main.js':66, 'app.js':66,
    'project.godot':90, 'project.unity':90, 'composer.json':90,
}

def _project_root(cid,path):
    base=root(cid)
    target=secure(cid,path)
    if target.is_file() and target.suffix.lower()=='.zip':
        # Uploaded archives use uploads/<8-hex>_<safe-name>.zip and unpack into
        # unpacked/<8-hex>_<safe-name>/, created by save_upload().
        extraction=base/'unpacked'/target.stem
        if not extraction.is_dir():
            # v1.0 incorrectly duplicated the random upload prefix when
            # naming extraction folders. Existing chats must remain readable.
            original_prefix=target.stem.split('_',1)[0]
            legacy=base/'unpacked'/(original_prefix+'_'+target.stem)
            if legacy.is_dir():extraction=legacy
            else:raise ValueError('پوشهٔ استخراج ZIP یافت نشد؛ فایل را دوباره بارگذاری کنید')
        return extraction, True
    if target.is_dir():return target,False
    if target.is_file():return target.parent,False
    raise ValueError('مسیر پروژه وجود ندارد')

def inspect_project(cid,path,preview_chars=8000,manifest_limit=100):
    """Return verified, bounded source evidence and manifest, not a model guess.

    Never execute source code, install dependencies or follow a symlink. It may
    inspect only a small beginning of selected text files; the full contents
    remain available through read_file / search_files.
    """
    base=root(cid)
    project,is_archive=_project_root(cid,path)
    if project.is_symlink():raise ValueError('Symlink projects are disabled')
    files=[]
    for p in iter_project_files(project):
        files.append(p)
    files.sort(key=lambda p:p.relative_to(project).as_posix().lower())
    type_counts={}
    for p in files:
        k=_PROJECT_EXTENSIONS.get(p.suffix.lower())
        if k:type_counts[k]=type_counts.get(k,0)+1
    priority=sorted(files,key=lambda p:(
        -(_IMPORTANT_NAMES.get(p.name.lower(),0)
          + (28 if p.parent == project else 0)
          + (25 if p.suffix.lower() in ('.sln','.csproj','.fsproj','.uproject') else 0)),
        len(p.relative_to(project).parts),
        p.relative_to(project).as_posix().lower()))
    excerpts=[]
    remaining=max(0,min(int(preview_chars),16000))
    for p in priority:
        if len(excerpts)>=7 or remaining<150:break
        relevance=_IMPORTANT_NAMES.get(p.name.lower(),0)
        if p.suffix.lower() in ('.sln','.csproj','.fsproj','.uproject'):relevance=90
        if relevance<60:continue
        try:
            if p.stat().st_size>5_000_000:continue
            text=extract_text(p)
            if text.startswith('[Binary file:') or text.startswith('[This file type'):continue
            excerpt=text[:min(1200,remaining)]
            excerpts.append({'path':p.relative_to(base).as_posix(),'excerpt':excerpt})
            remaining-=len(excerpt)
        except (OSError,UnicodeError,ValueError):pass
    names={p.name.lower() for p in files}
    if ('pyproject.toml' in names or 'requirements.txt' in names) and {'HTML','CSS','JavaScript'}.issubset(type_counts):
        project_kind='Python backend + HTML/CSS/JavaScript frontend'
    elif 'pyproject.toml' in names or 'requirements.txt' in names:
        project_kind='Python application/library'
    elif 'package.json' in names:
        project_kind='JavaScript/TypeScript web or Node project'
    elif any(p.suffix.lower()=='.csproj' for p in files):
        project_kind='C#/.NET project'
    elif 'cargo.toml' in names:
        project_kind='Rust project'
    elif 'pom.xml' in names:
        project_kind='Java/Maven project'
    elif 'project.godot' in names:
        project_kind='Godot project'
    elif 'project.unity' in names:
        project_kind='Unity project'
    elif {'index.html','style.css','app.js'} <= names:
        project_kind='HTML/CSS/JavaScript web project'
    else:
        top=sorted(type_counts,key=lambda k:-type_counts[k])
        project_kind=('Mixed project: '+', '.join(top[:4])) if top else 'Unknown / non-text project'
    manifest=[p.relative_to(base).as_posix() for p in files[:max(1,min(int(manifest_limit),250))]]
    return {
        'source_path':path,
        'archive_extracted':is_archive,
        'extracted_root':project.relative_to(base).as_posix(),
        'project_type':project_kind,
        'file_count':len(files),
        'language_counts':type_counts,
        'manifest':manifest,
        'manifest_omitted':max(0,len(files)-len(manifest)),
        'important_files':excerpts,
        'notice':'Evidence only; inspect further with search_files/read_file before detailed claims.'
    }
