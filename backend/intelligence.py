"""Cheap, deterministic code navigation; never invokes the model or runs uploaded source."""
from __future__ import annotations
import ast
import collections
import re
from pathlib import Path

_SYMBOL_PATTERNS = {
    '.js': [r'\b(?:export\s+)?(?:default\s+)?(?:async\s+)?function\s+([\w$]+)\s*\(',
            r'\bclass\s+([\w$]+)\b', r'\b(?:const|let)\s+([\w$]+)\s*=\s*(?:async\s*)?\([^\n]*?\)\s*=>'],
    '.ts': [r'\b(?:export\s+)?(?:default\s+)?(?:async\s+)?function\s+([\w$]+)\s*\(',
            r'\b(?:export\s+)?(?:abstract\s+)?class\s+([\w$]+)',r'\binterface\s+([\w$]+)',r'\btype\s+([\w$]+)\s*='],
    '.css': [r'^\s*([^{}\n]{1,90})\s*\{'],
    '.html': [r'<(?:main|section|article|nav|form)\b[^>]*\b(?:id|class)\s*=\s*["\']([^"\']+)'],
}
for ext,lang in (('.jsx','.js'),('.tsx','.ts'),('.scss','.css'),('.htm','.html')):
    _SYMBOL_PATTERNS[ext]=_SYMBOL_PATTERNS[lang]

def outline(path:Path,relative:str,limit:int=140):
    if not path.is_file() or path.is_symlink() or path.stat().st_size>2_000_000:
        return {'path':relative,'symbols':[],'notice':'Too large, missing or not a regular file'}
    ext=path.suffix.lower()
    if ext not in {'.py',*_SYMBOL_PATTERNS.keys()}:
        return {'path':relative,'symbols':[],'notice':'No symbol parser for this file type'}
    try:
        text=path.read_text(encoding='utf-8-sig')
    except (UnicodeError,OSError):
        return {'path':relative,'symbols':[],'notice':'Cannot decode as UTF-8'}
    symbols=[]
    if ext=='.py':
        try:
            tree=ast.parse(text)
        except SyntaxError as e:
            return {'path':relative,'symbols':[],'notice':f'Python syntax error at line {e.lineno}'}
        def walk(body,prefix='',depth=0):
            for n in body:
                if isinstance(n,(ast.ClassDef,ast.FunctionDef,ast.AsyncFunctionDef)):
                    kind='class' if isinstance(n,ast.ClassDef) else ('async function' if isinstance(n,ast.AsyncFunctionDef) else 'function')
                    symbols.append({'line':n.lineno,'end_line':getattr(n,'end_lineno',n.lineno),'kind':kind,'name':prefix+n.name})
                    if depth<3 and isinstance(n,ast.ClassDef):walk(n.body,prefix+n.name+'.',depth+1)
                    if len(symbols)>=limit:return
        walk(tree.body)
    else:
        patterns=[re.compile(p) for p in _SYMBOL_PATTERNS[ext]]
        for i,line in enumerate(text.splitlines()[:24000],1):
            for pattern in patterns:
                match=pattern.search(line)
                if match:
                    symbols.append({'line':i,'kind':'symbol' if ext not in {'.css','.scss'} else 'selector','name':match.group(1)[:100]})
                    break
            if len(symbols)>=limit:break
    return {'path':relative,'symbols':symbols,'truncated':len(symbols)>=limit}

def project_map(base:Path,folder:Path,max_files:int=1800):
    """Compact directory and language profile without reading file bodies."""
    from .workspace import iter_project_files
    if not folder.is_dir() or not folder.resolve().is_relative_to(base.resolve()):
        raise ValueError('Project directory not found')
    by_ext=collections.Counter();by_dir=collections.Counter();files=0;bytes_sum=0;big=[]
    for p in iter_project_files(folder):
        files+=1
        if files>max_files:break
        size=p.stat().st_size;bytes_sum+=size
        rel=p.relative_to(folder)
        by_ext[p.suffix.lower() or '[no extension]']+=1
        by_dir[(rel.parts[0] if len(rel.parts)>1 else '[root]')]+=1
        big.append((size,rel.as_posix()))
    return {'root':folder.relative_to(base).as_posix(),'indexed_files':min(files,max_files),'may_be_truncated':files>max_files,
        'size_bytes':bytes_sum,'extensions':by_ext.most_common(18),'top_folders':by_dir.most_common(20),
        'largest_files':[{'path':p,'bytes':n} for n,p in sorted(big,reverse=True)[:10]]}
