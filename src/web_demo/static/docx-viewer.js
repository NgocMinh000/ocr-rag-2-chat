'use strict';
// This renderer lives in an opaque-origin sandbox. It cannot access the app or network.
let received=false;
addEventListener('message',async event=>{
  if(event.source!==parent||received||event.data?.type!=='docx-source'||!(event.data.bytes instanceof ArrayBuffer))return;
  received=true;
  try{
    await docx.renderAsync(event.data.bytes,document.getElementById('document'),null,{
      inWrapper:true,ignoreWidth:false,ignoreHeight:false,breakPages:true,
      ignoreLastRenderedPageBreak:false,useBase64URL:true,renderAltChunks:false,
      renderComments:false,renderChanges:false,renderHeaders:true,renderFooters:true
    });
    document.getElementById('status').textContent='';
    parent.postMessage({type:'docx-rendered'},'*');
  }catch{
    document.getElementById('status').textContent='Không thể dựng bố cục DOCX. Dùng bản văn bản dự phòng hoặc tải file gốc.';
    parent.postMessage({type:'docx-error'},'*');
  }
});
// Document hyperlinks must not navigate the preview to untrusted destinations.
document.addEventListener('click',event=>{if(event.target.closest('a'))event.preventDefault();},true);
parent.postMessage({type:'docx-ready'},'*');
