'use strict';
const $=id=>document.getElementById(id);
let chatId=null,busy=false,aborter=null,pending=[],typingTimer=null,lastAssistant=null;
const firstWelcome=$('conversation').innerHTML;
let activeInspectorTab='files';
const nf=new Intl.NumberFormat('en-US');
const jsEsc=s=>String(s??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const safeUrl=s=>{try{const u=new URL(s,location.origin);return (['http:','https:'].includes(u.protocol) || (u.origin===location.origin && u.pathname.startsWith('/api/chats/'))) ? u.href : '#';}catch{return '#'}};
function inlineMarkdown(line){
 const escaped=jsEsc(line);
 // Any HTML from the model is escaped before formatting or linkification.
 return escaped.split(/(`[^`\n]+`)/g).map(part=>{
  if(part.startsWith('`')&&part.endsWith('`'))return '<code>'+part.slice(1,-1)+'</code>';
  return part.replace(/\[([^\]\n]{1,160})\]\(([^\s)]+)\)/g,(_m,label,url)=>{
   const destination=safeUrl(url.replaceAll('&amp;','&'));
   return destination==='#'?label:`<a href="${jsEsc(destination)}" target="_blank" rel="noopener noreferrer">${label}</a>`;
  }).replace(/\*\*([^*\n]+)\*\*/g,'<strong>$1</strong>')
    .replace(/\*([^*\n]+)\*/g,'<em>$1</em>');
 }).join('');
}
function highlightCode(code,lang){
 // Small local highlighter; no CDN, no HTML from untrusted model text.
 const tokens=String(code).split(/("(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|\/\/[^\n]*|#[^\n]*|\b(?:def|class|return|async|await|import|from|const|let|var|function|if|else|elif|for|while|try|except|catch|finally|yield|new|true|false|null|None|True|False|public|private|static|interface|export|default)\b|\b\d+(?:\.\d+)?\b)/g);
 return tokens.map(token=>{
  const escaped=jsEsc(token);
  if(/^(?:"|')/.test(token))return `<span class="codeString">${escaped}</span>`;
  if(/^(?:\/\/|#)/.test(token))return `<span class="codeComment">${escaped}</span>`;
  if(/^\d/.test(token))return `<span class="codeNumber">${escaped}</span>`;
  if(/^(?:def|class|return|async|await|import|from|const|let|var|function|if|else|elif|for|while|try|except|catch|finally|yield|new|true|false|null|None|True|False|public|private|static|interface|export|default)$/.test(token))return `<span class="codeKeyword">${escaped}</span>`;
  return escaped;
 }).join('');
}
function markdown(text){
 const lines=String(text||'').replace(/\r\n/g,'\n').split('\n');
 const result=[];let paragraph=[];let list=null;
 const flushP=()=>{if(paragraph.length){result.push('<p>'+paragraph.map(inlineMarkdown).join('<br>')+'</p>');paragraph=[]}};
 const flushL=()=>{if(list){result.push('</'+list+'>');list=null}};
 for(let i=0;i<lines.length;i++){
  const line=lines[i];const trimmed=line.trim();
  const fence=trimmed.match(/^```([\w.+-]{0,32})\s*$/);
  if(fence){
   flushP();flushL();const language=fence[1]||'text';const code=[];
   while(i+1<lines.length&&!/^```\s*$/.test(lines[i+1]))code.push(lines[++i]);
   if(i+1<lines.length)i++;
   result.push(`<div class="codeCard"><div class="codeToolbar"><span class="codeLanguage">${jsEsc(language)}</span><button class="copyCode" type="button" title="Copy code snippet">⧉ Copy code</button></div><pre><code class="codeBody">${highlightCode(code.join('\n'),language)}</code></pre></div>`);
   continue;
  }
  if(!trimmed){flushP();flushL();continue}
  const heading=trimmed.match(/^(#{1,3})\s+(.+)$/);
  if(heading){flushP();flushL();const n=heading[1].length;result.push(`<h${n}>${inlineMarkdown(heading[2])}</h${n}>`);continue}
  if(/^---+\s*$/.test(trimmed)){flushP();flushL();result.push('<hr>');continue}
  const listMatch=line.match(/^\s*(?:([-*+])|(\d+)\.)\s+(.+)$/);
  if(listMatch){flushP();const kind=listMatch[2]?'ol':'ul';if(list!==kind){flushL();result.push('<'+kind+'>');list=kind}result.push('<li>'+inlineMarkdown(listMatch[3])+'</li>');continue}
  flushL();
  if(/^>\s?/.test(trimmed)){flushP();result.push('<blockquote>'+inlineMarkdown(trimmed.replace(/^>\s?/,''))+'</blockquote>');continue}
  if(/^\|.*\|\s*$/.test(trimmed)&&i+1<lines.length&&/^\|?\s*[: -]+\|[:| -]+\|?\s*$/.test(lines[i+1].trim())){
   flushP();const split=x=>x.trim().replace(/^\|/,'').replace(/\|$/,'').split('|').map(v=>v.trim());
   const titles=split(trimmed);result.push('<div class="tableScroller"><table><thead><tr>'+titles.map(x=>'<th>'+inlineMarkdown(x)+'</th>').join('')+'</tr></thead><tbody>');i++;
   while(i+1<lines.length&&/^\|.*\|\s*$/.test(lines[i+1].trim())){
    const cells=split(lines[++i]);result.push('<tr>'+cells.map(x=>'<td>'+inlineMarkdown(x)+'</td>').join('')+'</tr>');
   }
   result.push('</tbody></table></div>');continue;
  }
  paragraph.push(line);
 }
 flushP();flushL();return result.join('');
}

const request=async(path,options={})=>{const r=await fetch(path,options);let d;try{d=await r.json()}catch{d={detail:await r.text()}}if(!r.ok)throw Error(d.detail||`HTTP ${r.status}`);return d};
const jsonOpts=(method,data)=>({method,headers:{'Content-Type':'application/json'},body:JSON.stringify(data)});
function toast(message){$('toast').textContent=message;$('toast').classList.remove('hidden');setTimeout(()=>$('toast').classList.add('hidden'),4000)}
function scrollDown(){$('conversation').scrollTop=$('conversation').scrollHeight}
function statusbar(message){$('statusBar').classList.toggle('hidden',!message);$('progressText').textContent=message||''}
function showWelcome(show){let w=$('conversation').querySelector('.welcome');if(w)w.classList.toggle('hidden',!show)}
function appendMessage(role,text='',attachments=[],stats=null){
 showWelcome(false);
 const outer=document.createElement('article');outer.className='message '+role;
 const avatar=document.createElement('div');avatar.className='avatar';avatar.textContent=role==='user'?'◉':'✦';
 const bubble=document.createElement('div');bubble.className='bubble';
 const content=document.createElement('div');content.className='messageText';content.dir='auto';content.innerHTML=markdown(text);
 const title=document.createElement('div');title.className='messageTitle';title.textContent=role==='assistant'?'✦ Assistant response':'◉ Your message';bubble.appendChild(title);
 bubble.appendChild(content);
 if(attachments.length){const label=document.createElement('div');label.className='attachmentNames';label.textContent='📎 '+attachments.join(' • ');bubble.appendChild(label)}
 const tool=document.createElement('div');tool.className='toolEvents hidden';bubble.appendChild(tool);
 const arts=document.createElement('div');arts.className='artifactlist';bubble.appendChild(arts);
 const meta=document.createElement('div');meta.className='meta';bubble.appendChild(meta);
 const actions=document.createElement('div');actions.className='msgActions';const copy=document.createElement('button');copy.textContent='⧉ Copy text';copy.onclick=async()=>{try{await navigator.clipboard.writeText(content.textContent||'');toast('Text copied')}catch{toast('Clipboard unavailable')}};actions.appendChild(copy);bubble.appendChild(actions);
 outer.appendChild(avatar);outer.appendChild(bubble);$('conversation').appendChild(outer);scrollDown();
 let queuedText=null,renderTimer=0;
 const renderQueued=()=>{renderTimer=0;if(queuedText!==null){content.innerHTML=markdown(queuedText);queuedText=null;scrollDown()}};
 const api={setText(t){queuedText=t;if(!renderTimer)renderTimer=setTimeout(renderQueued,65)},setRaw(t){queuedText=null;clearTimeout(renderTimer);renderTimer=0;content.textContent=t;scrollDown()},flush(){if(renderTimer)clearTimeout(renderTimer);renderQueued()},stats(s){if(s){let estimated=s.token_source!=='usage'&&s.token_source!=='server';meta.textContent=`Input ${nf.format(s.prompt_tokens||0)} · Output ${nf.format(s.completion_tokens||0)} · Total ${nf.format((s.prompt_tokens||0)+(s.completion_tokens||0))} tokens${estimated?' (estimated)':''}`}},tool(n,st,error,ms){tool.classList.remove('hidden');let row=[...tool.children].reverse().find(el=>el.dataset.tool===n&&el.classList.contains('running'));if(!row){row=document.createElement('div');row.dataset.tool=n;tool.appendChild(row)}row.classList.toggle('running',st==='running');row.textContent=(error?'⚠ ':st==='running'?'⟳ ':'✓ ')+n+(st==='running'?' • Running':` • Done${Number.isFinite(ms)?' ('+ms+'ms)':''}`);scrollDown()},artifact(name,url){if([...arts.children].some(x=>x.dataset.url===url))return;const a=document.createElement('a');a.className='artifact';a.dataset.url=url;a.textContent='⇩ Download '+name;a.href=safeUrl(url);a.download='';arts.appendChild(a);scrollDown()}};
 api.speed=(v)=>{const e=document.createElement('span');e.className='speedBadge';e.textContent='⚡ About '+nf.format(v)+' tokens/sec (including prompt processing)';meta.append(' · ',e)};
 api.restoreTrace=(rows)=>{for(const event of rows||[])api.tool(event.name,'done',event.error,event.ms)};
 api.userTokens=(n,source)=>{meta.textContent='Message text: '+nf.format(n)+' tokens'+(source==='estimated'?' (estimated)':'')};api.stats(stats);return api;
}
function loadChat(cid){
 if(busy)return;
 chatId=cid;pending=[];renderPending();$('conversation').innerHTML='';
 request(`/api/chats/${cid}`).then(({messages})=>{
  if(chatId!==cid)return;
  let total=0;lastPromptCount=0;
  for(const m of messages){let at=[];try{at=JSON.parse(m.attachments||'[]')}catch{}
   const msg=appendMessage(m.role,m.content,at);
   if(m.role==='assistant'){try{msg.restoreTrace(JSON.parse(m.tool_trace||'[]'))}catch{}msg.stats(m);lastPromptCount=m.last_prompt_tokens||0;total+=(m.prompt_tokens||0)+(m.completion_tokens||0)}else if(m.prompt_tokens){msg.userTokens(m.prompt_tokens,m.token_source)}
  }
  if(!messages.length)renderWelcome();$('totalTokens').dataset.raw=String(total);$('totalTokens').textContent=nf.format(total);updateContextMeter();scrollDown();renderChats();if(!$('inspector').classList.contains('hidden'))refreshInspector();
 }).catch(e=>toast(e.message));
}
function renderWelcome(){$('conversation').innerHTML=firstWelcome;}
async function renderChats(){const result=await request('/api/chats');$('chatList').innerHTML='';for(const c of result.chats){const el=document.createElement('div');el.className='chatitem'+(c.id===chatId?' active':'');const sel=document.createElement('button');sel.className='select';sel.title=c.title;sel.textContent='▧ '+(c.title==='گفت‌وگوی جدید'?'New chat':c.title);sel.onclick=()=>{loadChat(c.id);$('sidebar')?.classList.remove('open')};const rename=document.createElement('button');rename.className='rename';rename.textContent='✎';rename.title='Rename';rename.onclick=async()=>{const title=prompt('New chat title:',c.title);if(!title?.trim())return;try{await request(`/api/chats/${c.id}`,jsonOpts('PATCH',{title:title.trim()}));renderChats()}catch(e){toast(e.message)}};const del=document.createElement('button');del.className='delete';del.textContent='×';del.title='Delete chat and its files';del.onclick=async()=>{if(!confirm('Delete this chat and its files?'))return;await request(`/api/chats/${c.id}`,{method:'DELETE'});if(chatId===c.id){const r=await request('/api/chats');if(r.chats.length)loadChat(r.chats[0].id);else await newChat()}else renderChats()};el.append(sel,rename,del);$('chatList').appendChild(el)}}
async function newChat(){if(busy)return;let r=await request('/api/chats',{method:'POST'});loadChat(r.id);$('sidebar')?.classList.remove('open')}
function renderPending(){$('pending').innerHTML='';for(let i=0;i<pending.length;i++){const f=pending[i];let el=document.createElement('span');el.className='pendingItem';el.append(document.createTextNode((f.filename.toLowerCase().endsWith('.zip')?'📦 ':'📎 ')+f.filename+' ('+nf.format(f.extracted_count||f.indexed_files)+' file(s) '+(f.filename.toLowerCase().endsWith('.zip')?'extracted':'indexed')+')'));let rem=document.createElement('button');rem.textContent='×';rem.onclick=()=>{pending.splice(i,1);renderPending()};el.appendChild(rem);$('pending').appendChild(el)}}
async function uploadFiles(files){if(!chatId)await newChat();for(const f of files){if(f.size>50*1024*1024){toast('File exceeds 50 MB: '+f.name);continue}statusbar('Uploading and indexing: '+f.name);try{let fd=new FormData();fd.append('file',f,f.name);let data=await request(`/api/chats/${chatId}/upload`,{method:'POST',body:fd});pending.push(data);renderPending();toast(f.name.toLowerCase().endsWith('.zip')?'ZIP extracted: '+nf.format(data.extracted_count)+' file(s)':'File added: '+f.name)}catch(e){toast('File error: '+e.message)}finally{statusbar('')}}if(!$('inspector').classList.contains('hidden'))refreshInspector();}
function busyUI(b){busy=b;$('send').classList.toggle('hidden',b);$('stop').classList.toggle('hidden',!b);$('prompt').disabled=b;$('fileInput').disabled=b}
async function send(){
 if(busy)return;
 const text=$('prompt').value.trim();if(!text && !pending.length)return;
 if(!chatId)await newChat();
 const files=pending.map(x=>x.path), names=pending.map(x=>x.filename);const processingMode=$('mode').value;const allowPython=$('pythonEnable').checked;$('pythonEnable').checked=false;const enableVision=$('visionEnable').checked;
 pending=[];renderPending();$('prompt').value='';$('inputTokens').textContent='0 tokens';
 const userBubble=appendMessage('user',text||'Please inspect the attached files.',names);
 const output=appendMessage('assistant','');let current='';lastAssistant=output;
 busyUI(true);aborter=new AbortController();statusbar('Connecting to model...');
 try{
  const response=await fetch(`/api/chats/${chatId}/send`,{...jsonOpts('POST',{message:text,attachments:files,allow_python:allowPython,enable_vision:enableVision,mode:processingMode,language:'en'}),signal:aborter.signal});
  if(!response.ok)throw Error('Error HTTP '+response.status);
  const reader=response.body.getReader(),decoder=new TextDecoder();let buffer='',event='message',data=[];let finalStats=null;
  const dispatch=(kind,obj)=>{
   if(kind==='delta'){current+=obj.text||'';output.setText(current)}
   if(kind==='status')statusbar(obj.message);
   if(kind==='tool')output.tool(obj.name,obj.state,obj.error,obj.ms);
   if(kind==='artifact')output.artifact(obj.name,obj.url);
   if(kind==='done'){output.flush();finalStats=obj;output.stats({...obj,token_source:obj.token_source});if(obj.estimated_tokens_per_second){output.speed(obj.estimated_tokens_per_second)};if(obj.message_tokens)userBubble.userTokens(obj.message_tokens,obj.message_token_source);lastPromptCount=obj.last_request_prompt_tokens||0;const n=Number($('totalTokens').dataset.raw||'0')+(obj.total_tokens||0);$('totalTokens').dataset.raw=String(n);$('totalTokens').textContent=nf.format(n);updateContextMeter();if(!$('inspector').classList.contains('hidden'))refreshInspector()}
   if(kind==='error'){toast(obj.message);statusbar('');if(!current)output.setText('⚠ '+obj.message)}
  };

  const processBlock=block=>{let typ='message',lines=[];for(const line of block.split(/\r?\n/)){if(line.startsWith('event:'))typ=line.slice(6).trim();if(line.startsWith('data:'))lines.push(line.slice(5).trimStart())}if(lines.length){try{const obj=JSON.parse(lines.join('\n'));dispatch(typ,obj)}catch(e){console.warn('Invalid SSE',e)}}};
  while(true){const {value,done}=await reader.read();if(done)break;buffer+=decoder.decode(value,{stream:true});let at;while((at=buffer.indexOf('\n\n'))>=0){const block=buffer.slice(0,at);buffer=buffer.slice(at+2);processBlock(block)}}
  if(buffer.trim())processBlock(buffer);
  output.flush();await renderChats();
 }catch(e){if(e.name==='AbortError')toast('Request stopped; partial response may not be saved.');else{toast(e.message);output.setText(current||('⚠ '+e.message))}}
 finally{busyUI(false);statusbar('');aborter=null;scrollDown()}
}
function dialog(title,node){$('dialogTitle').textContent=title;$('dialogBody').innerHTML='';$('dialogBody').appendChild(node);$('overlay').classList.remove('hidden')}
function closeDialog(){$('overlay').classList.add('hidden')}
async function memoryDialog(){const {text}=await request('/api/memory');let div=document.createElement('div');div.innerHTML='<p>Short persistent notes appended to future requests. Maximum 2,500 characters.</p>';let ta=document.createElement('textarea');ta.value=text;ta.maxLength=2500;const save=document.createElement('button');save.className='action';save.textContent='Save memory';save.onclick=async()=>{await request('/api/memory',jsonOpts('PUT',{text:ta.value}));toast('Memory saved');closeDialog()};div.append(ta,save);dialog('Local memory',div)}
async function filesDialog(search=''){
 if(!chatId)return;
 const {files}=await request(`/api/chats/${chatId}/files`);const div=document.createElement('div');
 const input=document.createElement('input');input.type='search';input.placeholder='Search file contents (FTS5)';input.value=search;
 const results=document.createElement('div');results.style.marginTop='12px';const list=document.createElement('div');list.style.marginTop='18px';
 const show=()=>{list.innerHTML='';for(const f of files.slice(0,300)){let row=document.createElement('div');row.className='fileItem';let b=document.createElement('button');b.textContent=f.path;b.onclick=()=>filePreview(f.path);let a=document.createElement('a');a.textContent='⇩';a.title='Download file';a.href=`/api/chats/${chatId}/download?path=${encodeURIComponent(f.path)}`;row.append(b,a);if(f.path.toLowerCase().endsWith('.zip')){const scan=document.createElement('button');scan.textContent='📦 Inspect ZIP';scan.onclick=()=>projectPreview(f.path);row.append(scan)}list.appendChild(row)}};show();
 const find=async()=>{if(!input.value.trim()){results.innerHTML='';return}try{const data=await request(`/api/chats/${chatId}/search?q=${encodeURIComponent(input.value)}&limit=15`);results.innerHTML='';for(const hit of data.results){const item=document.createElement('div');item.className='fileItem';const b=document.createElement('button');b.textContent=hit.path+' (line '+hit.line+') · '+hit.excerpt;b.onclick=()=>filePreview(hit.path,hit.line);item.append(b);results.append(item)}if(!data.results.length)results.textContent='No results found.'}catch(e){results.textContent=e.message}};
 input.oninput=()=>{clearTimeout(typingTimer);typingTimer=setTimeout(find,350)};
 div.append(input,results,list);dialog('Browse and search files',div);
}
async function projectPreview(path){
 try{
  const d=await request(`/api/chats/${chatId}/inspect?path=${encodeURIComponent(path)}`);
  const div=document.createElement('div');
  const p=document.createElement('p');p.textContent=`Project type: ${d.project_type} | File count: ${nf.format(d.file_count)} | Folder: ${d.extracted_root}`;
  const pre=document.createElement('pre');pre.textContent='Files:\n'+d.manifest.join('\n')+(d.manifest_omitted?'\n... and '+d.manifest_omitted+' more files':'');
  div.append(p,pre,panelButton('◫ Folder map and file sizes',()=>mapPreview(path)));
  for(const item of d.important_files){const title=document.createElement('h3');title.textContent=item.path;const sample=document.createElement('pre');sample.textContent=item.excerpt;div.append(title,sample)}
  dialog('Verified inspection result for ZIP',div);
 }catch(e){toast(e.message)}
}
async function filePreview(path,start=1){try{const d=await request(`/api/chats/${chatId}/read?path=${encodeURIComponent(path)}&start=${start}&lines=120`);let div=document.createElement('div');let title=document.createElement('p');title.textContent=`${path} — lines ${d.start} to ${d.end} of ${d.total_lines}`;let pre=document.createElement('pre');pre.textContent=d.text;const link=document.createElement('a');link.href=`/api/chats/${chatId}/download?path=${encodeURIComponent(path)}`;link.textContent='⇩ Download file';link.style.color='var(--accent)';div.append(title,pre,link);const toolbar=document.createElement('div');toolbar.style.marginTop='12px';toolbar.append(panelButton('⌘ Functions and classes',()=>outlinePreview(path)));if(d.start>1)toolbar.append(panelButton('↑ Previous lines',()=>filePreview(path,Math.max(1,d.start-120)),'secondaryAction'));if(d.end<d.total_lines)toolbar.append(panelButton('↓ Next lines',()=>filePreview(path,d.end+1),'secondaryAction'));div.append(toolbar);dialog('File preview',div)}catch(e){toast(e.message)}}
async function exportZip(){if(!chatId)return;try{const d=await request(`/api/chats/${chatId}/export`,{method:'POST'});const a=document.createElement('a');a.href=d.download;a.download='';document.body.appendChild(a);a.click();a.remove();toast('file(s) ZIP ready')}catch(e){toast(e.message)}}
let timer=null;
$('prompt').oninput=()=>{clearTimeout(timer);timer=setTimeout(async()=>{if(!$('prompt').value.trim()){$('inputTokens').textContent='0 tokens';return}try{const d=await request('/api/tokens',jsonOpts('POST',{text:$('prompt').value}));$('inputTokens').textContent=nf.format(d.count)+' tokens'+(d.source==='estimated'?' ~':'')}catch{}},480)};
$('prompt').onkeydown=e=>{if(e.key==='Enter'&&(e.ctrlKey||e.metaKey)){e.preventDefault();send()}};
$('send').onclick=send;$('stop').onclick=()=>aborter?.abort();$('newChat').onclick=newChat;$('fileInput').onchange=e=>{uploadFiles([...e.target.files]);e.target.value=''};
$('openFiles').onclick=()=>filesDialog();$('openMemory').onclick=memoryDialog;$('exportAll').onclick=exportZip;
$('pythonEnable').onchange=e=>{if(e.target.checked&&!confirm('Warning: the Python execution tool sandbox is not secure and can access computer files. Enable only if you accept the risk.'))e.target.checked=false};
$('mobileMenu').onclick=()=>document.querySelector('.sidebar').classList.toggle('open');
$('closeDialog').onclick=closeDialog;$('overlay').onclick=e=>{if(e.target===$('overlay'))closeDialog()};
$('conversation').onclick=e=>{const codeBtn=e.target.closest('.copyCode');if(codeBtn){
 const code=codeBtn.closest('.codeCard')?.querySelector('code');if(code){navigator.clipboard.writeText(code.textContent||'').then(()=>{codeBtn.textContent='✓ Copied';setTimeout(()=>codeBtn.textContent='⧉ Copy code',1500)}).catch(()=>toast('Clipboard permission denied'))}return;
 }let btn=e.target.closest('[data-prompt]');if(btn){$('prompt').value=btn.dataset.prompt;$('prompt').focus();$('prompt').dispatchEvent(new Event('input'))}};
const drop=$('dropzone');drop.ondragover=e=>{e.preventDefault();drop.classList.add('dragging')};drop.ondragleave=()=>drop.classList.remove('dragging');drop.ondrop=e=>{e.preventDefault();drop.classList.remove('dragging');uploadFiles([...e.dataTransfer.files])};
async function refreshStatus(){try{const s=await request('/api/status');$('serverDot').classList.toggle('online',s.connected);$('serverText').textContent=s.connected?'Model connected':'Model not running';$('modelName').textContent=s.model==='—'?'No active model':s.model.split(/[\\/]/).pop();modelContext=s.context;$('contextTokens').textContent=nf.format(s.context);$('contextTokens').title='Source: '+s.context_source; const modelKey='local-ai-vision:'+String(s.model||'not-connected');
 if(window._visionModelKey!==modelKey){window._visionModelKey=modelKey;$('visionEnable').checked=getVisionPref(modelKey)==='true'}
 $('modelCaption').textContent=s.connected?'Connected to llama.cpp · localhost:8080':'Local model unavailable';updateContextMeter()}catch{$('serverText').textContent='Python server unavailable'}}
// v1.2 desktop workspace / conversation intelligence
let lastPromptCount=0,modelContext=32768;
function updateContextMeter(){const ratio=Math.min(100,Math.max(0,(lastPromptCount/Math.max(1,modelContext))*100));$('contextFill').style.width=ratio+'%';$('contextFill').title='Last request: '+nf.format(lastPromptCount)+' of '+nf.format(modelContext)+' tokens ('+ratio.toFixed(1)+'%)'}
function panelNotice(text){const el=document.createElement('p');el.className='panelHint';el.textContent=text;return el}
function panelButton(text,callback,cls='panelAction'){const b=document.createElement('button');b.textContent=text;b.className=cls;b.onclick=callback;return b}
function downloadLink(path){const a=document.createElement('a');a.className='treeDownload';a.href=`/api/chats/${chatId}/download?path=${encodeURIComponent(path)}`;a.title='Download file';a.textContent='⇩';a.download='';return a}
function inspectorOpen(tab='files'){$('inspector').classList.remove('hidden');activeInspectorTab=tab;refreshInspector()}
function inspectorClose(){$('inspector').classList.add('hidden')}
async function refreshInspector(){
 if($('inspector').classList.contains('hidden')||!chatId)return;
 for(const b of document.querySelectorAll('[data-inspect-tab]'))b.classList.toggle('active',b.dataset.inspectTab===activeInspectorTab);
 const body=$('inspectorBody');body.replaceChildren(panelNotice('Reading workspace...'));
 try{
  if(activeInspectorTab==='files')await renderFileTree(body);
  if(activeInspectorTab==='search')renderFileSearch(body);
  if(activeInspectorTab==='changes')await renderFileRevisions(body);
 }catch(e){body.replaceChildren(panelNotice('Error: '+e.message))}
}
async function renderFileTree(body){
 const data=await request(`/api/chats/${chatId}/files`);
 body.innerHTML='';const filter=document.createElement('input');filter.className='panelInput';filter.placeholder='File name or path...';
 const info=panelNotice(nf.format(data.files.length)+' files shown; for ZIP extracted, open the unpacked open.');
 const list=document.createElement('div');body.append(filter,info,list);
 const show=()=>{list.innerHTML='';let hits=data.files.filter(x=>x.path.toLowerCase().includes(filter.value.trim().toLowerCase()));if(!hits.length){list.append(panelNotice('No files found'));return}let prev='';
  for(const f of hits.slice(0,450)){let folder=f.path.split('/').slice(0,-1).join('/');if(folder!==prev){const h=document.createElement('div');h.className='panelHint';h.style.margin='12px 5px 4px';h.textContent='▾ '+(folder||'Root');list.append(h);prev=folder}
   const line=document.createElement('div');line.className='fileTreeItem';const open=document.createElement('button');open.textContent='▫ '+f.path.split('/').at(-1);open.title=f.path+' · '+nf.format(f.bytes)+' bytes';open.onclick=()=>filePreview(f.path);line.append(open,downloadLink(f.path));
   if(f.path.toLowerCase().endsWith('.zip')){const inspect=panelButton('⌕',()=>projectPreview(f.path),'treeDownload');inspect.title='Inspect ZIP';line.append(inspect)}list.append(line)
  }};filter.oninput=show;show();
 const footer=document.createElement('div');footer.style.marginTop='13px';footer.append(panelButton('⇩ Output ZIP entire project',exportZip));body.append(footer);
}
function renderFileSearch(body){body.innerHTML='';const input=document.createElement('input');input.className='panelInput';input.placeholder='For example: FastAPI or render_target';const results=document.createElement('div');body.append(input,panelNotice('Text search in indexed chunks using SQLite FTS5; the entire file is not sent to the model.'),results);
 const find=async()=>{const val=input.value.trim();results.innerHTML='';if(!val)return;try{const d=await request(`/api/chats/${chatId}/search?q=${encodeURIComponent(val)}&limit=30`);if(!d.results.length)results.append(panelNotice('No results found.'));for(const hit of d.results){const row=document.createElement('div');row.className='panelResult';const b=document.createElement('button');b.textContent=hit.path+' · line '+hit.line;b.onclick=()=>filePreview(hit.path,hit.line);const excerpt=document.createElement('div');excerpt.textContent=hit.excerpt;row.append(b,excerpt);results.append(row)}}catch(e){results.append(panelNotice(e.message))}};
 let debounce;input.oninput=()=>{clearTimeout(debounce);debounce=setTimeout(find,300)};input.focus();
}
async function renderFileRevisions(body){const data=await request(`/api/chats/${chatId}/revisions`);body.innerHTML='';body.append(panelNotice('Before each edit, the previous version is stored separately from exports. Undo requires your confirmation.'));
 if(!data.revisions.length){body.append(panelNotice('No edits recorded by tools yet.'));return}
 for(const r of data.revisions){const box=document.createElement('div');box.className='panelResult';const top=document.createElement('div');top.textContent='#'+r.id+' · '+r.path;const time=document.createElement('small');time.textContent=new Date(r.created*1000).toLocaleString('en-US')+(r.undone?' · restored':'');box.append(top,time);const b=panelButton('Show diff',()=>showDiff(r.id));b.style.margin='7px 0 0 7px';box.append(b);if(!r.undone)box.append(panelButton('↺ Undo last edit',undoLast,'secondaryAction'));body.append(box)}
}
async function showDiff(id){try{const d=await request(`/api/chats/${chatId}/diff?revision_id=${id}`);const div=document.createElement('div');const title=document.createElement('p');title.textContent='Revision '+d.revision_id+' — '+d.path;const pre=document.createElement('pre');pre.textContent=d.diff||'No text differences found (the edit may have been reverted).';div.append(title,pre);dialog('Compare file revisions',div)}catch(e){toast(e.message)}}
async function undoLast(){if(busy){toast('Wait for the model response to finish');return}if(!confirm('Undo the last recorded edit? This changes the actual file.'))return;try{const d=await request(`/api/chats/${chatId}/undo`,{method:'POST'});toast('Previous version restored: '+d.restored);refreshInspector()}catch(e){toast(e.message)}}
async function outlinePreview(path){try{const d=await request(`/api/chats/${chatId}/outline?path=${encodeURIComponent(path)}`);const div=document.createElement('div');div.append(panelNotice(d.notice||'Symbols were extracted from source without executing the file.'));if(!d.symbols.length)div.append(panelNotice('No functions or classes identified.'));for(const sym of d.symbols){const item=document.createElement('div');item.className='fileItem';const b=document.createElement('button');b.textContent=`${sym.kind}: ${sym.name} · line ${sym.line}`;b.onclick=()=>filePreview(path,sym.line);item.append(b);div.append(item)}dialog('Code structure: '+path,div)}catch(e){toast(e.message)}}
async function mapPreview(path){try{const d=await request(`/api/chats/${chatId}/map?path=${encodeURIComponent(path)}`);const div=document.createElement('div');const pre=document.createElement('pre');pre.textContent=JSON.stringify(d,null,2);div.append(panelNotice('Lightweight project map; only paths and sizes were read.'),pre);dialog('Project map',div)}catch(e){toast(e.message)}}
async function statsDialog(){if(!chatId)return;try{const d=await request(`/api/chats/${chatId}/stats`);const div=document.createElement('div');const grid=document.createElement('div');grid.className='statgrid';for(const [label,value] of [['Messages',d.messages],['round trips',d.turns],['Recorded input tokens',d.input_tokens],['Recorded output tokens',d.output_tokens],['Total processing',d.total_tokens]]){const cell=document.createElement('div');cell.className='statcell';const l=document.createElement('small');l.textContent=label;const b=document.createElement('b');b.textContent=nf.format(value);cell.append(l,b);grid.append(cell)}div.append(grid);
 const total=Math.max(1,d.total_tokens);const ratio=d.input_tokens/total*100;const cap=document.createElement('p');cap.textContent='Model input/output token ratio';const bar=document.createElement('div');bar.className='usagebar';const left=document.createElement('i');left.style.width=ratio+'%';const right=document.createElement('i');right.className='output';right.style.width=(100-ratio)+'%';bar.append(left,right);div.append(cap,bar);
 div.append(panelNotice('Statistics are based on token usage reported by llama-server ; when unavailable usage, figures are estimated. Total means cumulative usage, not current context length.'));
 const h=document.createElement('h3');h.textContent='Recent model calls';div.append(h);for(const u of d.recent_usage.slice(-12).reverse()){const row=document.createElement('div');row.className='fileItem';row.textContent=new Date(u.created*1000).toLocaleString('en-US')+' · '+nf.format(u.prompt_tokens)+' Input + '+nf.format(u.completion_tokens)+' Output · '+u.tools+' tools'+(u.token_source==='estimated'?' (estimated)':'');div.append(row)}dialog('Model usage statistics',div)
 }catch(e){toast(e.message)}}
async function historyDialog(){if(!chatId)return;const div=document.createElement('div');div.append(panelNotice('Export this chat as Markdown or JSON . Attachments are not included in history exports; use the ZIP project export instead.'));for(const [format,label] of [['md','⇩ Download Markdown'],['json','⇩ Download JSON']]){const link=document.createElement('a');link.className='artifact';link.style.display='inline-block';link.style.margin='7px';link.textContent=label;link.href=`/api/chats/${chatId}/history/export?format=${format}`;link.download='';div.append(link)}dialog('Export history',div)}
async function chatSearchDialog(){if(!chatId)return;const div=document.createElement('div');const input=document.createElement('input');input.type='search';input.placeholder='Search sent and received messages...';const results=document.createElement('div');results.style.marginTop='15px';div.append(input,results);dialog('Search chat history',div);let debounce;input.oninput=()=>{clearTimeout(debounce);debounce=setTimeout(async()=>{results.innerHTML='';if(!input.value.trim())return;try{const r=await request(`/api/chats/${chatId}/messages/search?q=${encodeURIComponent(input.value)}&limit=40`);if(!r.results.length)results.append(panelNotice('No results found'));for(const m of r.results){const item=document.createElement('div');item.className='panelResult';const heading=document.createElement('strong');heading.textContent=(m.role==='user'?'You':'Assistant')+' · '+new Date(m.created*1000).toLocaleString('en-US');const txt=document.createElement('div');txt.textContent=m.content.slice(0,800);item.append(heading,txt);results.append(item)}}catch(e){results.append(panelNotice(e.message))}},250)};input.focus()}
function getVisionPref(key){try{return localStorage.getItem(key)}catch{return null}}
function setVisionPref(key,val){try{localStorage.setItem(key,val)}catch{}}
$('visionEnable').addEventListener('change',()=>setVisionPref(window._visionModelKey||'local-ai-vision:not-connected',String($('visionEnable').checked)));
async function contextLibraryDialog(){if(!chatId)return;try{const d=await request(`/api/chats/${chatId}/context-library`);const div=document.createElement('div');const grid=document.createElement('div');grid.className='statgrid';
for(const [k,v] of [['Indexed text (estimated)',d.estimated_tokens+' tokens'],['Library target','1,000,000+ tokens'],['Actual server context',d.server.connected?d.server.context+' tokens':'Unknown (server stopped)'],['Indexed files',d.indexed_files],['File chunks',d.file_chunks],['History chunks',d.history_chunks]]){const cell=document.createElement('div');cell.className='statcell';const label=document.createElement('small');label.textContent=k;const number=document.createElement('b');number.textContent=v;cell.append(label,number);grid.append(cell)}div.append(grid,panelNotice('This library stores and searches files and chats on SSD . One million indexed tokens does not mean they all fit in the model context. Actual server capacity is shown above.'));
const inp=document.createElement('input');inp.className='panelInput';inp.placeholder='Search older messages...';const results=document.createElement('div');div.append(inp,results);let timer;inp.oninput=()=>{clearTimeout(timer);timer=setTimeout(async()=>{results.innerHTML='';if(!inp.value.trim())return;try{const data=await request(`/api/chats/${chatId}/memory/search?q=${encodeURIComponent(inp.value)}&limit=8`);for(const m of data.matches){const b=document.createElement('div');b.className='panelResult';b.textContent='#'+m.message_id+' · '+m.role+' · '+m.excerpt;results.append(b)}if(!data.matches.length)results.textContent='No results found.'}catch(e){results.textContent=e.message}},250)};
dialog('Virtual context library',div)}catch(e){toast(e.message)}}
$('openContextLibrary').onclick=contextLibraryDialog;
$('openProjectPanel').onclick=()=>inspectorOpen('files');$('toggleInspector').onclick=()=>{$('inspector').classList.contains('hidden')?inspectorOpen('files'):inspectorClose()};$('closeInspector').onclick=inspectorClose;
$('openChanges').onclick=()=>inspectorOpen('changes');$('openStats').onclick=statsDialog;$('exportHistory').onclick=historyDialog;$('findMessages').onclick=chatSearchDialog;
for(const tab of document.querySelectorAll('[data-inspect-tab]'))tab.onclick=()=>inspectorOpen(tab.dataset.inspectTab);
window.addEventListener('keydown',e=>{if((e.ctrlKey||e.metaKey)&&e.key.toLowerCase()==='k'){e.preventDefault();chatSearchDialog()}if((e.ctrlKey||e.metaKey)&&e.shiftKey&&e.key.toLowerCase()==='f'){e.preventDefault();inspectorOpen('search')}if((e.ctrlKey||e.metaKey)&&e.key.toLowerCase()==='n'){e.preventDefault();newChat()}});

(async()=>{try{await refreshStatus();const d=await request('/api/chats');if(d.chats.length)loadChat(d.chats[0].id);else await newChat();setInterval(refreshStatus,20000)}catch(e){toast('Startup error: '+e.message)}})();

// v1.4: local runtime manager. No browser-supplied shell commands are executed.
let modelManagerToken=null;
async function managerRequest(path,body){
 if(!modelManagerToken)modelManagerToken=(await request('/api/models/security')).token;
 return request(path,{method:'POST',headers:{'Content-Type':'application/json','X-Local-Studio-Token':modelManagerToken},body:JSON.stringify(body||{})});
}
function managerRow(container,label,field,button){const row=document.createElement('div');row.className='modelRow';const lab=document.createElement('label');lab.textContent=label;row.append(lab,field);if(button)row.append(button);container.append(row);return row}
function managerInput(placeholder,value=''){const inp=document.createElement('input');inp.type='text';inp.placeholder=placeholder;inp.value=value;return inp}
function managerButton(name,handler){const b=document.createElement('button');b.textContent=name;b.onclick=handler;return b}
async function modelManagerDialog(){
 let previous;
 try{previous=await request('/api/models/info')}catch(e){toast(e.message);return}
 const cfg=previous.settings||{};
 const box=document.createElement('div');box.className='modelManager';
 const intro=document.createElement('p');intro.className='modelManagerIntro';intro.textContent='GGUF engine: llama-server.exe | Safetensors engine: Transformers (optional). Select a model with the folder/file button; files ending in .tmp cannot be run.';box.append(intro);
 const model=managerInput('Full path to .gguf or folder containing config.json and safetensors',cfg.last_model||'');
 const exe=managerInput('Path to llama-server.exe',cfg.exe_path||'');
 const hf=managerInput('Python executable in .venv-hf (for safetensors)',cfg.hf_python||'.venv-hf\\Scripts\\python.exe');
 const result=document.createElement('div');result.className='modelSummary';result.textContent='Select a model and click Inspect model.';
 const state=document.createElement('div');state.className='modelSummary';
 const log=document.createElement('pre');log.className='modelLog';log.textContent='';
 async function choose(kind,input){try{const data=await managerRequest('/api/models/browse?kind='+kind,{});if(data.path){input.value=data.path;if(input===model)await analyze()}}catch(e){toast(e.message)}}
 managerRow(box,'Model file or folder',model,managerButton('Select GGUF',()=>choose('gguf',model)));
 const root=managerInput('llama.cpp or model storage folder',cfg.model_root||'');
 managerRow(box,'Models folder',root,managerButton('Select folder',()=>choose('root',root)));
 const found=document.createElement('select');const foundRow=document.createElement('div');foundRow.className='modelRow';
 foundRow.append(managerButton('⌕ Find models in folder',async()=>{try{const d=await managerRequest('/api/models/discover',{path:root.value.trim()});found.innerHTML='';const empty=new Option(d.models.length?'Select a model':'No models found','');found.add(empty);for(const item of d.models){const opt=new Option(item.name+' · '+item.format,item.path);found.add(opt)}if(d.exe_path)exe.value=d.exe_path;toast(nf.format(d.models.length)+' models found'+(d.truncated?' (scan limited)':''))}catch(e){toast(e.message)}}),found);
 found.onchange=()=>{if(found.value){model.value=found.value;analyze()}};box.append(foundRow);
 const folderRow=document.createElement('div');folderRow.className='modelRow';const folder=managerButton('Select safetensors folder',()=>choose('safetensors',model));folderRow.append(folder,managerButton('Inspect model',analyze));box.append(folderRow);
 managerRow(box,'llama.cpp engine',exe,managerButton('Select EXE',()=>choose('exe',exe)));
 managerRow(box,'Python safetensors',hf);
 const mode=document.createElement('select');for(const [value,label] of [['auto','Automatic based on RAM/VRAM + Test'],['safe','Economy: up to 16,384'],['balanced','Balanced: up to 32,768'],['max','Declared maximum; retry with reduced capacity'],['custom','Custom capacity']]){const opt=new Option(label,value);mode.add(opt)}mode.value=cfg.mode||'auto';
 managerRow(box,'Context mode',mode);
 const ctx=document.createElement('input');ctx.type='number';ctx.min='1024';ctx.max='1048576';ctx.value='32768';
 const layers=document.createElement('input');layers.type='number';layers.min='0';layers.max='200';layers.value=String(cfg.gpu_layers==='auto'||cfg.gpu_layers==null?16:cfg.gpu_layers);
 const layersAuto=document.createElement('input');layersAuto.type='checkbox';layersAuto.checked=cfg.gpu_layers==='auto'||cfg.gpu_layers==null;
 layers.disabled=layersAuto.checked;layersAuto.onchange=()=>{layers.disabled=layersAuto.checked};
 managerRow(box,'Custom context',ctx);
 const gpuRow=managerRow(box,'GPU layers',layers);gpuRow.append(layersAuto,document.createTextNode(' Automatically select based on VRAM'));
 const profile=document.createElement('select');for(const [v,t] of [['balanced','Balanced · GPU + RAM'],['fast','Quick · Larger batches'],['low_memory','Low memory · Suitable for large models']])profile.add(new Option(t,v));profile.value=cfg.profile||'balanced';
 managerRow(box,'Speed profile',profile);
 const cache=document.createElement('select');for(const [v,t] of [['q8_0','KV Compressed Q8 (Recommended for long contexts)'],['f16','KV Full precision F16 (Higher memory usage)'],['q4_0','KV Compressed Q4 (Lower memory usage; possible accuracy loss)']])cache.add(new Option(t,v));cache.value=cfg.kv_cache||'q8_0';
 managerRow(box,'KV cache type',cache);
 const vis=document.createElement('input');vis.type='checkbox';vis.checked=false;
 const visRow=managerRow(box,'Vision with mmproj',vis);visRow.append(document.createTextNode(' Only vision-capable GGUF models with mmproj.gguf'));
 const hint=document.createElement('p');hint.className='modelHint';hint.textContent='Declared model context is extracted from GGUF or config.json. Successful startup at a given value does not prove full-context inference. On an RTX 3060 with 32 GB RAM, maximum mode may take a long time or run out of memory. The app reduces capacity after failures.';box.append(hint);
 box.append(result);
 let selected=null;
 async function analyze(){try{selected=await managerRequest('/api/models/inspect',{path:model.value.trim()});const m=selected;result.textContent=`Name: ${m.name}\nFormat: ${m.format} · Engine: ${m.engine}\nModel: ${m.architecture}\nWeight size: ${m.weights_gib} GiB\nDeclared context: ${m.declared_context||'Unknown'} tokens\nKV estimated 32K: ${m.kv_32k_gib_estimate??'Unknown'} GiB\nPotential vision support: ${m.vision_possible?'Yes, depends on engine/model':'Unknown / no'}\n${m.context_note}\n${m.runtime_advice||''}`;if(m.format==='safetensors')vis.checked=false}catch(e){selected=null;result.textContent='Error: '+e.message}}
 const run=managerButton('▶ Launch model with selected settings',async()=>{
  if(!selected||selected.path!==model.value.trim()){await analyze();if(!selected)return}
  if(mode.value==='max'&&!confirm('Running at the maximum declared context may exhaust RAM/VRAM or take a long time to load. Continue?'))return;
  try{const old=await request('/api/models/info');if(old.active&&!confirm('Stop the currently managed model and replace it with the selected one?'))return;const resp=await managerRequest('/api/models/start',{path:model.value.trim(),exe_path:exe.value.trim(),mode:mode.value,context:Number(ctx.value),gpu_layers:layersAuto.checked?'auto':Number(layers.value),hf_python:hf.value.trim(),vision:vis.checked,profile:profile.value,kv_cache:cache.value});toast(resp.message);await update()}catch(e){toast(e.message);state.textContent='Error: '+e.message}
 });
 const stop=managerButton('■ Stop managed server',async()=>{if(!confirm('Stop the model launched by this app?'))return;try{await managerRequest('/api/models/stop',{});await update();await refreshStatus()}catch(e){toast(e.message)}});stop.classList.add('danger');
 const control=document.createElement('div');control.className='modelRow';control.append(run,stop,managerButton('↻ Refresh status',update));box.append(control,state,log);
 let timer;
 async function update(){try{const d=await request('/api/models/info');const j=d.job||{};const gpu=d.gpu||{};state.textContent=`Status: ${j.state||'idle'} · ${j.details||''}\n${d.active?'App-managed server is running.':'Managed server is stopped.'}${d.external_server?' An external server on port 8080 is running.':''}\nGPU: ${gpu.name||'Not detected'} · VRAM free: ${gpu.vram_free_mib??'?'} MiB · GPU utilization: ${gpu.gpu_util_percent??'?'}%\nRAM free: ${gpu.ram_available_gib??'?'} GiB\nAcceleration: ${d.acceleration?.backend||'unverified'} · ${d.acceleration?.message||''}\nContext accepted at startup: ${d.current?.context_reported||'—'}\nFull-context response validation: not performed`;
  log.textContent=(j.log||[]).join('\n');if(j.state==='running')refreshStatus();
 }catch(e){state.textContent=e.message}}
 dialog('Automatic model management',box);await update();
 // Do not keep polling when dialog is closed or replaced.
 timer=setInterval(()=>{if($('overlay').classList.contains('hidden')||!box.isConnected){clearInterval(timer);return}update()},3500);
}
$('openModelManager').onclick=modelManagerDialog;
$('openAcceleration').onclick=async()=>{
 try{const d=await request('/api/models/info'),gpu=d.gpu||{},acc=d.acceleration||{};
 const panel=document.createElement('div');panel.className='acceleratorPanel';
 const metric=(label,value)=>{const card=document.createElement('div');card.className='acceleratorMetric';card.append(Object.assign(document.createElement('small'),{textContent:label}),Object.assign(document.createElement('strong'),{textContent:String(value)}));return card};
 const grid=document.createElement('div');grid.className='acceleratorGrid';
 grid.append(metric('Graphics card',gpu.name||'Not detected'),metric('VRAM free',gpu.vram_free_mib!=null?(gpu.vram_free_mib/1024).toFixed(1)+' GiB':'—'),metric('RAM free',gpu.ram_available_gib!=null?gpu.ram_available_gib+' GiB':'—'),metric('Utilization GPU',gpu.gpu_util_percent!=null?gpu.gpu_util_percent+'%':'—'),metric('Engine',acc.backend||'Not checked'));
 panel.append(grid,panelNotice(acc.message||'To use CUDA, launch the model with a CUDA-enabled llama.cpp server.'),panelButton('◈ Configure model launch',modelManagerDialog));
 dialog('Accelerator CPU and GPU',panel);
 }catch(e){toast(e.message)}
};

const localeLink=document.querySelector('.languageSwitch');
localeLink.addEventListener('click',e=>{if(busy){e.preventDefault();toast('Finish or stop the response before switching languages.')}});
