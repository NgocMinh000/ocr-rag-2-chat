'use strict';
const $ = id => document.getElementById(id);
const labels = {queued:'Đang chờ',processing:'Đang xử lý',storing:'Hoàn thiện kết quả',completed:'Hoàn tất',failed:'Lỗi xử lý',canceled:'Đã hủy'};
let selectedFile=null, serverFile=null, sourceMode='local', selectedJob=null, tab='text', engineReady=false, uploading=false, current=null, pollBusy=false;
const cache = new Map();
let historyKey='';
let sourceInfo=null, sourceJob=null, annotationKey='', inspectionInfo=null, cropOffset=0, cropKey='', cropLoading=false, scrollSync=false;
const size = bytes => bytes > 1048576 ? `${(bytes/1048576).toFixed(1)} MiB` : `${Math.ceil(bytes/1024)} KiB`;
async function api(path, options) {
  const r = await fetch(path, options);
  if (!r.ok) { let message=`HTTP ${r.status}`; try {const body=await r.json(); message=typeof body.detail==='string'?body.detail:message;} catch {} throw new Error(message); }
  return r;
}
function chooseFile(file) {
  if (!file) return;
  if (!/\.(pdf|docx|png|jpe?g|jp2|webp|gif|bmp|tiff?)$/i.test(file.name) || file.size > 250*1024*1024 || !file.size) { $('upload-status').textContent='Chọn file PDF, DOCX hoặc ảnh không rỗng, tối đa 250 MiB.'; return; }
  selectedFile=file; $('file-title').textContent=file.name; $('file-description').textContent=`${size(file.size)} · nhấn để đổi file`; $('upload-status').textContent='';
  $('method').disabled=/\.docx$/i.test(file.name); updateHint(); syncSubmit();
}
function updateHint() { $('route-hint').textContent=$('method').disabled?'DOCX dùng Office native của MinerU để trích xuất nội dung; không ép OCR các ảnh nhúng.':$('method').value==='ocr'?'Nhận dạng lại các trang bằng OCR. Phù hợp để kiểm tra khả năng đọc dấu tiếng Việt.':'Tự động giữ text layer khi có; sử dụng VietOCR cho trang cần OCR.'; }
$('method').onchange=updateHint; $('file').onchange=e=>chooseFile(e.target.files[0]);
for (const event of ['dragenter','dragover']) $('dropzone').addEventListener(event,e=>{e.preventDefault();$('dropzone').classList.add('drag');});
for (const event of ['dragleave','drop']) $('dropzone').addEventListener(event,e=>{e.preventDefault();$('dropzone').classList.remove('drag');});
$('dropzone').addEventListener('drop',e=>chooseFile(e.dataTransfer.files[0]));
async function health() {
  try { const h=await (await api('/api/health')).json(); engineReady=h.status==='ready'; $('engine').className=`engine-status ${engineReady?'ready':'failed'}`; $('engine').querySelector('span').textContent=engineReady?`Sẵn sàng · ${h.gpu?.replace('NVIDIA GeForce ','') || 'GPU'}`:h.status==='checking'?'Engine đang khởi động…':'Engine chưa sẵn sàng'; $('engine-error').classList.toggle('hidden',engineReady); $('engine-error').textContent=h.error||''; document.querySelector('.search-panel').classList.toggle('hidden',h.search?.enabled===false); }
  catch(e) {engineReady=false;$('engine').className='engine-status failed';$('engine').querySelector('span').textContent='Mất kết nối máy chủ';}
  syncSubmit();
}
async function history() {
  const list=await (await api('/api/jobs')).json(); const key=JSON.stringify(list.map(j=>[j.id,j.status]))+selectedJob;
  if(key===historyKey)return list; historyKey=key; $('history').replaceChildren();$('history-select').replaceChildren(new Option('Chọn phiên gần đây',''));
  if (!list.length) {const p=document.createElement('p');p.className='muted';p.textContent='Chưa có tài liệu.';$('history').append(p);}
  for(const job of list){const b=document.createElement('button');b.className=selectedJob===job.id?'selected':'';b.dataset.status=job.status;if(selectedJob===job.id)b.setAttribute('aria-current','true');const dot=document.createElement('span');dot.className='dot';dot.setAttribute('aria-hidden','true');const name=document.createElement('span');name.className='history-name';name.textContent=job.filename;const meta=document.createElement('small');meta.textContent=`${labels[job.status]} · ${when(job.created_at)}`;b.append(dot,name,meta);b.onclick=()=>selectJob(job.id);$('history').append(b);$('history-select').append(new Option(`${job.filename} · ${labels[job.status]}`,job.id));}
  $('history-select').value=selectedJob||'';
  return list;
}
function when(seconds){const d=new Date(seconds*1000),now=new Date();const time=d.toLocaleTimeString('vi-VN',{hour:'2-digit',minute:'2-digit'});return d.toDateString()===now.toDateString()?time:`${time} · ${d.toLocaleDateString('vi-VN',{day:'2-digit',month:'2-digit'})}`;}
function link(name, label, target) { const a=document.createElement('a');a.href=`/api/jobs/${selectedJob}/artifacts/${name.split('/').map(encodeURIComponent).join('/')}?download=true`;a.textContent=label;target.append(a); }
async function selectJob(id){ selectedJob=id; current=null; tab='text';sourceInfo=null;sourceJob=null;annotationKey='';inspectionInfo=null;cropOffset=0;cropKey='';
  for(const name of ['source-pages','annotation-pages','crop-list'])$(name).replaceChildren();
  $('source-text').classList.add('hidden');$('docx-preview').classList.add('hidden');$('docx-preview').removeAttribute('src');$('source-viewport').classList.remove('hidden');$('page-controls').classList.add('hidden');$('source-message').textContent='Đang mở tài liệu gốc…';$('annotation-message').textContent='Đang chờ kết quả khoanh vùng…';$('annotation-download').classList.add('hidden');$('bbox-legend').classList.add('hidden');$('crop-details').classList.remove('hidden');
  $('empty').classList.add('hidden');$('result').classList.remove('hidden');$('compare-empty').classList.add('hidden');$('comparison').classList.remove('hidden');await refreshJob();await history(); }
async function refreshJob(){if(!selectedJob)return;const id=selectedJob;const job=await (await api(`/api/jobs/${id}`)).json();if(id!==selectedJob)return;current=job;$('job-name').textContent=job.filename;$('job-badge').className=`badge ${job.status}`;$('job-badge').textContent=labels[job.status];
  const m=job.manifest;const processor=m?.processor==='office_native'?'Office native':m?.processor==='mineru_pipeline'?'MinerU pipeline · VietOCR':job.suffix==='.docx'?'Office native':'MinerU pipeline';
  const turn=orientationNote(m);
  $('job-info').textContent=`${size(job.size)} · ${processor} · ${job.suffix==='.docx'?'Trích xuất DOCX':job.parse_method==='ocr'?'Ép OCR':'Tự động'}${turn.label}${m?` · ${m.duration_seconds}s`:''}`;
  $('job-info').textContent+=indexNote(job);
  $('job-orientation').textContent=turn.warning;
  $('job-error').classList.toggle('hidden',!job.error);$('job-error').textContent=job.error||'';$('downloads').replaceChildren();$('artifacts').replaceChildren();
  if(m){link('document.md','Markdown',$('downloads'));link('content_list.json','Content JSON',$('downloads'));link('manifest.json','manifest.json',$('artifacts'));for(const name of Object.keys(m.artifacts)){if(!['document.md','content_list.json'].includes(name)&&!name.startsWith('inspection/'))link(name,name.startsWith('corrected.')?`Bản đã chỉnh sửa (${name})`:name,$('artifacts'));}}
  $('artifacts').classList.toggle('hidden',!m);await Promise.all([renderTab(),refreshComparison()]);await refreshChunks();
}
async function renderTab(){if(!current)return;const job=current,id=selectedJob,renderingTab=tab;document.querySelectorAll('[data-tab]').forEach(b=>{const on=b.dataset.tab===tab;b.classList.toggle('active',on);b.setAttribute('aria-selected',on);b.tabIndex=on?0:-1;if(on)$('content').setAttribute('aria-labelledby',b.id);});
  $('content').classList.toggle('code',tab==='json'||tab==='log');
  const running=['queued','processing','storing'].includes(job.status);$('processing').classList.toggle('hidden',!running||tab==='source');$('processing-title').textContent=job.status==='queued'?'Tài liệu đang chờ lượt xử lý…':job.status==='storing'?'Đang hoàn thiện kết quả…':'Engine đang xử lý tài liệu…';
  let text='';try{if(tab==='log'){text=(await (await api(`/api/jobs/${id}/log`)).json()).text;}else if(job.status==='completed'){const name=tab==='json'?'content_list.json':'document.md', key=id+name;if(!cache.has(key)){const r=await api(`/api/jobs/${id}/artifacts/${name}`);cache.set(key,await r.text());}text=cache.get(key);if(tab==='json')text=JSON.stringify(JSON.parse(text),null,2);}else{text=job.status==='failed'?'Xử lý không thành công. Mở tab Nhật ký engine để xem nguyên nhân.':'Kết quả sẽ xuất hiện khi tài liệu xử lý hoàn tất.';}}catch(e){text=e.message;}
  if(id===selectedJob&&renderingTab===tab&&$('content').textContent!==text){$('content').textContent=text;if(tab==='log')$('content').scrollTop=$('content').scrollHeight;}
}
// Pages the engine turned upright before OCR (manifest.orientation), shown next to the job and on the source pane.
function orientationNote(m){
  const o=m?.orientation;if(!o)return{label:'',warning:''};
  const pages=o.pages||[],turned=pages.filter(p=>p.rotated),unsure=pages.filter(p=>p.warning==='uncertain').map(p=>p.page);
  const flat=m?.corrected?.dewarped_pages?.length?' · Đã nắn phẳng':'';
  const label=(turned.length===1?` · Đã tự xoay ${turned[0].rotated}°${o.checked_pages>1?` (trang ${turned[0].page})`:''}`:turned.length?` · Đã tự xoay ${turned.length} trang`:'')+flat;
  const warning=[unsure.length?`Không chắc hướng trang ${unsure.join(', ')}: giữ nguyên hướng gốc, kiểm tra lại kết quả trang này.`:'',
    o.skipped_reason?.startsWith('error')?`Không dò được hướng trang (${o.skipped_reason.slice(7)}); tài liệu được xử lý như khi tắt tự xoay.`:'',
    m?.dewarp?.skipped_reason?.startsWith('error')?`Không nắn phẳng được (${m.dewarp.skipped_reason.slice(7)}); ảnh được xử lý như khi tắt nắn phẳng.`:''].filter(Boolean).join(' ');
  return{label,warning};
}
function buildPages(target, mode){
  target.replaceChildren();if(!sourceInfo||sourceInfo.kind!=='pdf')return;
  for(let number=1;number<=sourceInfo.pages;number++){
    const figure=document.createElement('figure');figure.dataset.page=String(number);
    const label=document.createElement('figcaption');label.textContent=`Trang ${number} / ${sourceInfo.pages}`;
    const turned=mode==='source'?sourceInfo.rotations?.[number]:0;
    const a=document.createElement('a');a.href=`/api/jobs/${selectedJob}/pages/${number}?mode=${mode}${turned?`&rotated=${turned}`:''}`;a.target='_blank';a.rel='noopener';a.title=`Mở ảnh trang ${number} kích thước lớn`;
    const img=document.createElement('img');const dims=sourceInfo.sizes?.[number-1]||[595,842];img.width=Math.round(dims[0]);img.height=Math.round(dims[1]);img.loading='lazy';img.decoding='async';img.alt=`${mode==='source'?'Tài liệu gốc':`MinerU ${mode}`} · trang ${number}`;img.src=a.href;
    img.onerror=()=>{label.textContent=`Trang ${number}: lỗi tải ảnh — bấm để mở / thử lại`;};a.append(img);figure.append(label,a);target.append(figure);
  }
  target.className=`document-pages zoom-${$('zoom').value}`;
}
function renderAnnotations(){
  if(!current)return;
  const mode=$('annotation-mode').value, available=inspectionInfo?.visualizations?.includes(mode);
  const paged=sourceInfo?.kind==='pdf';$('annotation-mode').disabled=!paged;$('sync-scroll').disabled=!paged;
  if(available&&sourceInfo?.kind==='pdf'){
    const key=selectedJob+mode;if(annotationKey!==key){annotationKey=key;buildPages($('annotation-pages'),mode);if($('sync-scroll').checked){const a=$('source-viewport'),b=$('annotation-viewport');b.scrollTop=a.scrollTop/Math.max(1,a.scrollHeight-a.clientHeight)*Math.max(0,b.scrollHeight-b.clientHeight);}}
    $('annotation-message').textContent='';$('bbox-legend').classList.remove('hidden');$('annotation-download').href=`/api/jobs/${selectedJob}/visualizations/${mode}`;$('annotation-download').classList.remove('hidden');
  }else{
    $('annotation-pages').replaceChildren();annotationKey='';$('annotation-download').classList.add('hidden');$('bbox-legend').classList.add('hidden');
    $('annotation-message').textContent=current.suffix==='.docx'?'DOCX được MinerU xử lý bằng Office native, không chạy detector và không xuất layout/span theo trang. Kết quả trích xuất nằm bên dưới. Để kiểm tra khoanh vùng, hãy dùng PDF.':['queued','processing'].includes(current.status)?'Đang chờ MinerU hoàn tất và xuất bản khoanh vùng layout/span…':'Phiên này chưa có bản khoanh vùng. Upload và xử lý lại với phiên bản web mới; nếu vẫn thiếu, xem nhật ký engine.';
  }
}
$('annotation-mode').onchange=()=>{renderAnnotations();};
$('zoom').onchange=()=>{for(const id of ['source-pages','annotation-pages'])$(id).className=`document-pages zoom-${$('zoom').value}`;};
$('page-jump').onchange=()=>{for(const id of ['source','annotation']){const viewport=$(id+'-viewport'),figure=$(id+'-pages').querySelector(`[data-page="${$('page-jump').value}"]`);if(figure)viewport.scrollTop+=figure.getBoundingClientRect().top-viewport.getBoundingClientRect().top-10;}};
for(const [from,to] of [['source','annotation'],['annotation','source']])$(from+'-viewport').addEventListener('scroll',()=>{
  if(scrollSync||!$('sync-scroll').checked||!annotationKey)return;
  const a=$(from+'-viewport'),b=$(to+'-viewport');scrollSync=true;
  b.scrollTop=a.scrollTop/Math.max(1,a.scrollHeight-a.clientHeight)*Math.max(0,b.scrollHeight-b.clientHeight);
  b.scrollLeft=a.scrollLeft;requestAnimationFrame(()=>{scrollSync=false;});
},{passive:true});
$('crop-prev').onclick=()=>{cropOffset=Math.max(0,cropOffset-30);cropKey='';refreshComparison();};
$('crop-next').onclick=()=>{cropOffset+=30;cropKey='';refreshComparison();};
addEventListener('message',async event=>{
  if(event.source!==$('docx-preview').contentWindow||event.origin!=='null'||current?.suffix!=='.docx')return;
  if(event.data?.type==='docx-ready'){
    const id=selectedJob;
    try{const bytes=await (await api(`/api/jobs/${id}/source`)).arrayBuffer();if(id===selectedJob)$('docx-preview').contentWindow.postMessage({type:'docx-source',bytes},'*',[bytes]);}
    catch(e){$('source-message').textContent=e.message;$('source-viewport').classList.remove('hidden');$('docx-preview').classList.add('hidden');}
  }else if(event.data?.type==='docx-error'){$('source-message').textContent='Không dựng được bố cục DOCX; hiển thị nội dung văn bản gốc.';$('source-viewport').classList.remove('hidden');$('docx-preview').classList.add('hidden');}
});
async function refreshComparison(){
  const id=selectedJob, job=current;if(!job)return;
  $('original-download').href=`/api/jobs/${id}/source`;
  // Reload once the job completes: the engine may have turned pages, and the source pane must match.
  const sourceKey=`${id}:${(job.manifest?.orientation?.pages||[]).filter(p=>p.rotated).map(p=>`${p.page}/${p.rotated}`).join(',')}:${job.manifest?.corrected?.artifact||''}`;
  if(sourceJob!==sourceKey){
    sourceJob=sourceKey;
    try{const info=await (await api(`/api/jobs/${id}/preview`)).json();if(id!==selectedJob)return;
      sourceInfo=info;
      if(info.kind==='pdf'){const turnedPages=Object.keys(info.rotations||{});const fixed=info.corrected;$('source-description').textContent=fixed?`Bản đã chỉnh sửa (${[fixed.rotated_pages.length?'đã xoay':'',fixed.dewarped_pages.length?'đã nắn phẳng':''].filter(Boolean).join(', ')}) · đúng ảnh engine đã OCR`:info.source==='image'?(turnedPages.length?`Ảnh gốc · đã tự xoay ${info.rotations[turnedPages[0]]}° như engine trước khi OCR`:'Ảnh gốc (đã xoay theo EXIF như engine) · không qua OCR'):(turnedPages.length?`Cuộn liên tục toàn bộ trang gốc · trang ${turnedPages.join(', ')} hiển thị theo hướng engine đã tự xoay`:'Cuộn liên tục toàn bộ trang gốc · không qua OCR');$('page-controls').classList.remove('hidden');$('page-jump').replaceChildren();for(let n=1;n<=info.pages;n++)$('page-jump').append(new Option(String(n),String(n)));$('page-count').textContent=`/ ${info.pages}`;$('source-message').textContent='';buildPages($('source-pages'),'source');}
      else{$('source-description').textContent='DOCX cuộn liên tục · bố cục có thể khác Word';$('source-text').textContent=info.text;$('source-text').classList.remove('hidden');$('source-message').textContent=info.truncated?'Bản xem trước văn bản giới hạn 1 triệu ký tự.':'';if(info.rich_preview){$('docx-preview').src=`/docx-viewer.html?job=${id}`;$('docx-preview').classList.remove('hidden');$('source-viewport').classList.add('hidden');}}
      renderAnnotations();
    }catch(e){if(id===selectedJob)$('source-message').textContent=e.message;}
  }
  if(cropLoading)return;cropLoading=true;
  try{
    const offset=cropOffset;const info=await (await api(`/api/jobs/${id}/inspection?offset=${offset}&limit=30`)).json();if(id!==selectedJob||offset!==cropOffset)return;
    inspectionInfo=info;renderAnnotations();const key=JSON.stringify(info)+job.status;if(key===cropKey)return;cropKey=key;
    $('crop-count').textContent=`${info.captured} crop`;$('crop-list').replaceChildren();
    $('crop-prev').disabled=offset===0;$('crop-next').disabled=offset+30>=info.captured;
    $('crop-range').textContent=info.captured?`${offset+1}–${Math.min(offset+30,info.captured)} / ${info.captured}`:'Chưa có crop';
    $('crop-warning').textContent=[info.truncated?`Đã lưu ${info.captured}/${info.total} crop (giới hạn 1.000 ảnh / 64 MiB). OCR vẫn xử lý toàn bộ.`:'',info.error||''].filter(Boolean).join(' ');
    if(!info.crops.length){const p=document.createElement('p');p.className='pane-message';p.textContent=job.suffix==='.docx'?'DOCX dùng Office native: trích xuất nội dung trực tiếp, không tạo crop VietOCR. Kết quả nằm bên dưới.':!info.available?info.reason:job.status==='completed'?'Engine không gọi VietOCR cho tài liệu này. PDF có text layer có thể được trích xuất trực tiếp; chọn Ép OCR để kiểm tra crop nhận dạng.':job.status==='failed'?'Engine đã dừng trước khi lưu crop. Xem nhật ký bên dưới.':'Đang chờ MinerU tách vùng chữ và gọi VietOCR…';$('crop-list').append(p);}
    for(const crop of info.crops){
      const card=document.createElement('article');card.className='crop-card';
      const heading=document.createElement('div');heading.className='crop-label';heading.textContent=`CROP ${String(crop.id).padStart(3,'0')} · ${crop.width} × ${crop.height} px`;
      const a=document.createElement('a');a.href=`/api/jobs/${id}/crops/${encodeURIComponent(crop.filename)}`;a.target='_blank';a.rel='noopener';a.title='Mở ảnh crop kích thước gốc';
      const img=document.createElement('img');img.src=a.href;img.alt=`Crop ${crop.id} trước nhận dạng`;img.loading='lazy';a.append(img);
      const text=document.createElement('p');text.textContent=crop.text??'Đang nhận dạng…';
      card.append(heading,a,text);$('crop-list').append(card);
    }
  }catch(e){if(id===selectedJob)$('crop-warning').textContent=e.message;}finally{cropLoading=false;}
}
const tabButtons=[...document.querySelectorAll('[data-tab]')];
tabButtons.forEach((b,i)=>{b.onclick=()=>{tab=b.dataset.tab;renderTab();};b.onkeydown=e=>{const step=e.key==='ArrowRight'?1:e.key==='ArrowLeft'?-1:0;if(!step)return;e.preventDefault();const next=tabButtons[(i+step+tabButtons.length)%tabButtons.length];next.focus();next.click();};});
$('submit').onclick=async()=>{const fromServer=sourceMode==='server';if((fromServer?!serverFile:!selectedFile)||uploading)return;const file=selectedFile,picked=serverFile;uploading=true;syncSubmit();$('upload-status').textContent=fromServer?'Đang lấy file trên server…':'Đang tải file lên máy chủ…';try{const key=globalThis.crypto?.randomUUID?.()||`web-${Date.now()}-${Math.random().toString(36).slice(2)}`;const method=$('method').disabled?'auto':$('method').value;const request=fromServer?api(`/api/jobs/from-server?path=${encodeURIComponent(picked.path)}&inspection=true&parse_method=${method}`,{method:'POST',headers:{'Idempotency-Key':key}}):api(`/api/jobs?filename=${encodeURIComponent(file.name)}&inspection=true&parse_method=${method}`,{method:'POST',body:file,headers:{'Content-Type':'application/octet-stream','Idempotency-Key':key}});const job=await (await request).json();$('upload-status').textContent='Đã nhận file, đang xếp hàng xử lý.';await selectJob(job.id);}catch(e){$('upload-status').textContent=e.message;}finally{uploading=false;syncSubmit();}};
$('refresh').onclick=()=>history().catch(e=>{$('upload-status').textContent=e.message;});
$('history-select').onchange=e=>{if(e.target.value)selectJob(e.target.value);};
async function poll(){if(pollBusy)return;pollBusy=true;try{await health();await history();if(selectedJob)await refreshJob();}catch(e){$('upload-status').textContent=e.message;}finally{pollBusy=false;}}
poll();setInterval(poll,2500);

function syncSubmit(){ $('submit').disabled=!engineReady||uploading||!(sourceMode==='server'?serverFile:selectedFile); }
function pickedName(){ return sourceMode==='server'?serverFile?.name||'':selectedFile?.name||''; }
function syncMethod(){ $('method').disabled=/\.(docx|pptx|xlsx|txt)$/i.test(pickedName()); updateHint(); }
function setSource(mode){
  sourceMode=mode;
  document.querySelectorAll('[data-source]').forEach(b=>{const on=b.dataset.source===mode;b.classList.toggle('active',on);b.setAttribute('aria-selected',on);b.tabIndex=on?0:-1;});
  $('dropzone').classList.toggle('hidden',mode!=='local');$('server-browser').classList.toggle('hidden',mode!=='server');
  $('limits').textContent=mode==='server'?'PDF, DOCX, ảnh (PNG/JPG/TIFF…), PPTX, XLSX, TXT · tối đa 250 MiB':'PDF, DOCX hoặc ảnh · tối đa 250 MiB · PDF tối đa 200 trang';
  $('upload-status').textContent='';syncMethod();syncSubmit();
  if(mode==='server'&&!serverLoaded)loadServer(localStorage.getItem('server-dir')||'');
}
document.querySelectorAll('[data-source]').forEach(b=>{b.onclick=()=>setSource(b.dataset.source);b.onkeydown=e=>{if(e.key==='ArrowLeft'||e.key==='ArrowRight'){e.preventDefault();const next=sourceMode==='local'?'server':'local';setSource(next);$(`source-${next}`).focus();}};});
let serverLoaded=false, serverDir=null;
const icons={dir:'<path d="M3 7a2 2 0 0 1 2-2h4l2 2h8a2 2 0 0 1 2 2v8a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2z"/>',file:'<path d="M14 3H7a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2V8z"/><path d="M14 3v5h5"/>',up:'<path d="M12 19V5m0 0-6 6m6-6 6 6"/>'};
function serverButton(type, name, meta, onclick){
  const b=document.createElement('button');b.type='button';b.dataset.type=type;
  const svg=document.createElementNS('http://www.w3.org/2000/svg','svg');svg.setAttribute('viewBox','0 0 24 24');svg.setAttribute('aria-hidden','true');svg.innerHTML=icons[type];
  const label=document.createElement('span');label.className='entry-name';label.textContent=name;const small=document.createElement('small');small.textContent=meta||'';
  b.append(svg,label,small);b.onclick=onclick;return b;
}
function serverNote(html){const p=document.createElement('p');p.className='server-note';p.innerHTML=html;$('server-list').replaceChildren(p);}
async function loadServer(path){
  let data;
  try{data=await (await api(`/api/server-files?path=${encodeURIComponent(path)}`)).json();}
  catch(e){if(path){localStorage.removeItem('server-dir');}serverNote('');$('server-list').firstChild.textContent=e.message;return;}
  serverLoaded=true;
  if(!data.enabled){$('server-path-form').classList.add('hidden');serverNote('Tính năng đang tắt. Khởi động lại server với <code>--server-files /thư/mục</code> (hoặc biến môi trường <code>OCR_ENGINE_SERVER_FILE_ROOTS</code>) để chọn file có sẵn trên server.');return;}
  $('server-path-form').classList.remove('hidden');serverDir=data.path;$('server-path').value=data.path||'';
  if(data.path)localStorage.setItem('server-dir',data.path);else localStorage.removeItem('server-dir');
  const list=[];
  if(data.path)list.push(serverButton('up','..',data.parent?'':'danh sách gốc',()=>loadServer(data.parent||'')));
  for(const e of data.entries){
    if(e.type==='dir'){list.push(serverButton('dir',e.name,'',()=>loadServer(e.path)));continue;}
    const b=serverButton('file',e.name,size(e.size),()=>{serverFile=e;document.querySelectorAll('#server-list button.selected').forEach(x=>x.classList.remove('selected'));b.classList.add('selected');$('server-selected').replaceChildren('Đã chọn: ',Object.assign(document.createElement('strong'),{textContent:e.path}));$('upload-status').textContent='';syncMethod();syncSubmit();});
    if(serverFile?.path===e.path)b.classList.add('selected');
    list.push(b);
  }
  $('server-list').replaceChildren(...list);
  if(!data.entries.length){const p=document.createElement('p');p.className='server-note';p.textContent='Không có thư mục con hoặc file được hỗ trợ.';$('server-list').append(p);}
  if(data.truncated){const p=document.createElement('p');p.className='server-note';p.textContent='Chỉ hiển thị 2000 mục đầu tiên.';$('server-list').append(p);}
  $('server-list').scrollTop=0;
}
$('server-path-form').onsubmit=e=>{e.preventDefault();loadServer($('server-path').value.trim());};

// Chunk để embedding: /api/jobs/{id}/chunks (chuẩn hóa + chia đoạn tính trên content_list.json).
const chunkInks=['#0f766e','#1d5fb3','#b42318','#7a3fb0','#b26b00','#0e7490','#be185d','#4d7c0f'];
const chunkKinds={text:'Đoạn văn',title:'Tiêu đề',table:'Bảng',equation:'Công thức',image_caption:'Chú thích ảnh',chart_caption:'Chú thích biểu đồ'};
let chunkKey='', chunkData=null, chunkPick=-1;
function chunkBoxes(u){
  const md=u.metadata||{};
  const boxes=(md.bboxes&&md.bboxes.length?md.bboxes:[u.bbox]).filter(Boolean);
  const cont=new Set();
  if(md.continuationBlocks){const n=(md.blockIndices||[]).length;boxes.forEach((b,i)=>{if(i>=n)cont.add(i);});}
  return boxes.map((b,i)=>({b,cont:cont.has(i)}));
}
const pct=b=>`left:${b[0]/10}%;top:${b[1]/10}%;width:${Math.max(0,b[2]-b[0])/10}%;height:${Math.max(0,b[3]-b[1])/10}%`;
async function refreshChunks(){
  const job=current,id=selectedJob;
  if(!job||job.status!=='completed'){$('chunk-card').classList.add('hidden');chunkKey='';return;}
  const key=id+':'+(job.manifest?.duration_seconds||'')+':'+(sourceInfo?.kind||'');
  if(key===chunkKey)return;chunkKey=key;chunkData=null;chunkPick=-1;
  $('chunk-card').classList.remove('hidden');$('chunk-body').classList.add('hidden');$('chunk-summary').textContent='';
  $('chunk-message').textContent='Đang chuẩn hóa và chia chunk…';
  try{const data=await (await api(`/api/jobs/${id}/chunks`)).json();if(id!==selectedJob)return;chunkData=data;renderChunks();}
  catch(e){if(id===selectedJob){$('chunk-message').textContent=`Không tạo được chunk: ${e.message}`;chunkKey='';}}
}
function renderChunks(){
  const d=chunkData;if(!d)return;
  const units=d.units;
  if(!units.length){$('chunk-message').textContent='Tài liệu không có nội dung để chia chunk.';return;}
  const flagged=units.filter(u=>u.metadata.lowQuality||u.metadata.quality.unknownChars).length;
  $('chunk-summary').textContent=`${units.length} chunk từ ${d.blocks} khối · ${d.tokens.min}–${d.tokens.max} token (TB ${d.tokens.mean}, trần ${d.maxTokens}) · ${d.furniture.length} header/footer loại · ${d.skipped.length} bị bỏ · ${flagged} cần xem lại · ${d.tokenCounter.startsWith('bge-m3')?'token BGE-M3':'token ước lượng'}`;
  $('chunk-message').textContent='';$('chunk-body').classList.remove('hidden');
  const pages=[...new Set(units.map(u=>u.pageIndex))].sort((a,b)=>a-b);
  $('chunk-page').replaceChildren(...pages.map(p=>new Option(`${p+1}${sourceInfo?.pages?` / ${sourceInfo.pages}`:''}`,String(p))));
  // Trang: ảnh trang engine đã OCR (preview) + khung theo bbox 0–1000.
  const paged=sourceInfo?.kind==='pdf';
  const pageWrap=$('chunk-pages');pageWrap.replaceChildren();
  if(!paged){const p=document.createElement('p');p.className='pane-message';p.textContent='Không có ảnh trang cho loại tài liệu này (ví dụ DOCX dùng Office native); xem danh sách chunk bên phải.';pageWrap.append(p);}
  else for(const p of pages){
    const fig=document.createElement('figure');fig.className='chunk-page';fig.dataset.page=String(p);
    const cap=document.createElement('figcaption');cap.textContent=`Trang ${p+1}`;
    const turned=sourceInfo.rotations?.[p+1];
    const img=document.createElement('img');img.loading='lazy';img.alt=`Trang ${p+1} có khung chunk`;
    const dims=sourceInfo.sizes?.[p]||[595,842];img.width=Math.round(dims[0]);img.height=Math.round(dims[1]);
    img.src=`/api/jobs/${selectedJob}/pages/${p+1}?mode=source${turned?`&rotated=${turned}`:''}`;
    fig.append(cap,img);
    units.forEach((u,i)=>{if(u.pageIndex!==p)return;chunkBoxes(u).forEach((x,k)=>{const b=document.createElement('div');b.className='cbox'+(x.cont?' cont':'');b.dataset.i=String(i);b.style.cssText=`--c:${chunkInks[i%8]};${pct(x.b)}`;b.title=`Chunk ${i+1}`;if(!k){const s=document.createElement('span');s.textContent=String(i+1);b.append(s);}fig.append(b);});});
    for(const f of d.furniture){if(f.page!==p||!f.bbox)continue;const b=document.createElement('div');b.className='cbox furn';b.style.cssText=pct(f.bbox);b.title=`${f.kind}: ${f.text}`;fig.append(b);}
    pageWrap.append(fig);
  }
  renderChunkList();
  if(pendingUnit){const i=d.units.findIndex(u=>u.unitId===pendingUnit);pendingUnit=null;if(i>=0)showChunk(i);}
}
function renderChunkList(){
  const d=chunkData;if(!d)return;const mode=$('chunk-filter').value,page=Number($('chunk-page').value);
  const list=$('chunk-list');list.replaceChildren();
  d.units.forEach((u,i)=>{
    const md=u.metadata,q=md.quality;
    const flag=md.lowQuality?'Có thể là OCR rác':q.unknownChars?`${q.unknownChars} ký tự “?”`:'';
    if(mode==='page'&&u.pageIndex!==page)return;if(mode==='flag'&&!flag)return;
    const card=document.createElement('article');card.className='chunk'+(i===chunkPick?' on':'');card.dataset.i=String(i);card.tabIndex=0;card.style.setProperty('--c',chunkInks[i%8]);
    const head=document.createElement('div');head.className='chunk-head';
    const add=(cls,text)=>{const s=document.createElement('span');if(cls)s.className=cls;s.textContent=text;head.append(s);};
    add('chunk-num',String(i+1));add('chunk-kind',chunkKinds[u.kind]||u.kind);add('',`trang ${u.pageIndex+1}`);
    add('',`${md.tokens.text} token${md.tokens.embed!==md.tokens.text?` · embed ${md.tokens.embed}`:''}`);
    if(u.chunkCount>1)add('',`phần ${u.chunkIndex+1}/${u.chunkCount}`);
    if(q.lang==='en')add('','tiếng Anh');
    if(flag)add('chunk-flag',flag);
    card.append(head);
    const sec=document.createElement('div');sec.className='chunk-sec';sec.textContent=md.sectionPath.length?`Mục: ${md.sectionPath.join(' › ')}`:'Chưa thuộc mục nào';card.append(sec);
    if(u.embedText!==u.text){const c=document.createElement('div');c.className='chunk-ctx';c.textContent=`+ ngữ cảnh embed: ${u.embedText.slice(0,u.embedText.length-u.text.length).trim()}`;card.append(c);}
    const t=document.createElement('div');t.className='chunk-text';t.textContent=u.text;card.append(t);
    list.append(card);
  });
  if(!list.children.length){const p=document.createElement('p');p.className='pane-message';p.textContent=mode==='flag'?'Không có chunk nào cần xem lại.':'Không có chunk trên trang này.';list.append(p);}
}
function pickChunk(i,scrollTo){
  chunkPick=i;document.querySelectorAll('#chunk-card .on').forEach(e=>e.classList.remove('on'));
  document.querySelectorAll(`#chunk-card [data-i="${i}"]`).forEach(e=>e.classList.add('on'));
  const viewport=scrollTo==='page'?$('chunk-pages'):$('chunk-list');
  const el=scrollTo==='page'?$('chunk-pages').querySelector(`.cbox[data-i="${i}"]`):$('chunk-list').querySelector(`.chunk[data-i="${i}"]`);
  if(el){viewport.scrollTop+=el.getBoundingClientRect().top-viewport.getBoundingClientRect().top-40;}
  const u=chunkData?.units[i];if(u&&scrollTo==='page')$('chunk-page').value=String(u.pageIndex);
}
$('chunk-pages').addEventListener('click',e=>{const b=e.target.closest('.cbox[data-i]');if(b)pickChunk(Number(b.dataset.i),'list');});
$('chunk-list').addEventListener('click',e=>{const c=e.target.closest('.chunk');if(c)pickChunk(Number(c.dataset.i),'page');});
$('chunk-list').addEventListener('keydown',e=>{const c=e.target.closest('.chunk');if(c&&(e.key==='Enter'||e.key===' ')){e.preventDefault();pickChunk(Number(c.dataset.i),'page');}});
$('chunk-page').onchange=()=>{const fig=$('chunk-pages').querySelector(`[data-page="${$('chunk-page').value}"]`);if(fig){const v=$('chunk-pages');v.scrollTop+=fig.getBoundingClientRect().top-v.getBoundingClientRect().top-24;}if($('chunk-filter').value==='page')renderChunkList();};
$('chunk-filter').onchange=renderChunkList;

// Tìm kiếm: POST /api/search (BGE-M3 dense + sparse trong Qdrant). Nhấn kết quả mở job và tô chunk đó.
let pendingUnit=null;
const indexStates={pending:'chờ index',indexing:'đang index',failed:'index lỗi',skipped:'không index',deleted:'đã xóa khỏi index'};
function indexNote(job){const s=job.index_state;if(!s)return '';if(s==='indexed')return ` · Đã index ${job.index_info?.points??''} chunk`;return ` · ${indexStates[s]||s}${s==='failed'&&job.index_info?.error?` (${job.index_info.error.slice(0,120)})`:''}`;}
function showChunk(i){$('chunk-filter').value='all';renderChunkList();pickChunk(i,'page');pickChunk(i,'list');$('chunk-card').scrollIntoView({behavior:'smooth',block:'start'});}
async function openHit(hit){
  if(hit.job_id===selectedJob&&chunkData){const i=chunkData.units.findIndex(u=>u.unitId===hit.unit_id);if(i>=0){showChunk(i);return;}}
  pendingUnit=hit.unit_id;await selectJob(hit.job_id);
}
$('search-form').addEventListener('submit',async e=>{
  e.preventDefault();const query=$('search-query').value.trim();if(!query)return;
  const list=$('search-results');$('search-status').textContent='Đang tìm…';list.replaceChildren();
  try{
    const r=await (await api('/api/search',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({query,limit:10,mode:$('search-mode').value})})).json();
    $('search-status').textContent=r.results.length?`${r.results.length} kết quả · ${Math.round(r.took_ms)} ms`:'Không có kết quả. Tài liệu cần được index (tự động sau khi OCR xong).';
    for(const hit of r.results){
      const b=document.createElement('button');b.type='button';b.className='search-hit';
      const head=document.createElement('span');head.className='search-hit-head';head.textContent=`${hit.filename} · trang ${hit.page+1}`;
      const score=document.createElement('small');score.textContent=hit.score.toFixed(3);head.append(score);
      const text=document.createElement('span');text.className='search-hit-text';text.textContent=hit.text.length>220?hit.text.slice(0,220)+'…':hit.text;
      b.append(head,text);b.onclick=()=>openHit(hit).catch(err=>{$('search-status').textContent=err.message;});list.append(b);
    }
  }catch(err){$('search-status').textContent=`Không tìm được: ${err.message}`;}
});
