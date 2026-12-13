"""Web demo:  python app.py  ->  open http://127.0.0.1:5000"""
from flask import Flask, request, jsonify, render_template_string
from nlp import build_bot
app = Flask(__name__); bot = build_bot(retrain=True)

PAGE = """<!doctype html><html lang=en><head><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>CampusBot - NLP Helpdesk</title><style>
:root{--bg:#f4f6fb;--card:#fff;--ink:#1d2433;--mut:#667;--acc:#2f5bea;--bot:#eef2ff}
*{box-sizing:border-box}body{margin:0;font:16px/1.45 system-ui,Segoe UI,Roboto,sans-serif;background:var(--bg);color:var(--ink)}
.wrap{max-width:760px;margin:0 auto;padding:20px 16px}h1{font-size:22px;margin:0 0 2px}p.sub{margin:0 0 14px;color:var(--mut)}
#chat{background:var(--card);border-radius:14px;padding:14px;height:56vh;overflow:auto;box-shadow:0 2px 10px #0001}
.m{max-width:85%;padding:9px 12px;border-radius:12px;margin:8px 0;white-space:pre-wrap}.u{background:var(--acc);color:#fff;margin-left:auto}.b{background:var(--bot)}
.meta{font-size:12px;color:var(--mut);margin-top:4px}form{display:flex;gap:8px;margin-top:12px}input{flex:1;padding:12px;border:1px solid #cbd2e1;border-radius:10px;font:inherit}
button{padding:0 18px;border:0;border-radius:10px;background:var(--acc);color:#fff;font:inherit;cursor:pointer}.chips{margin-top:10px}.chips span{display:inline-block;background:#fff;border:1px solid #cbd2e1;border-radius:99px;padding:4px 10px;margin:3px;font-size:13px;cursor:pointer}
</style></head><body><div class=wrap><h1>CampusBot</h1><p class=sub>NLP-based campus helpdesk: intent detection + FAQ answering</p>
<div id=chat></div><form id=f><input id=q placeholder="Ask e.g. when is the last date to pay fees?" autocomplete=off autofocus><button>Send</button></form>
<div class=chips id=chips></div></div><script>
const chat=document.getElementById('chat'),q=document.getElementById('q');
function add(t,c,meta){const d=document.createElement('div');d.className='m '+c;d.textContent=t;if(meta){const s=document.createElement('div');s.className='meta';s.textContent=meta;d.appendChild(s)}chat.appendChild(d);chat.scrollTop=1e9}
async function ask(t){add(t,'u');const r=await fetch('/ask',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({q:t})});const j=await r.json();
 add(j.answer,'b',(j.intent?('intent: '+j.intent+' | '):'')+'confidence: '+(j.confidence*100).toFixed(0)+'% | top-3: '+j.top.map(x=>x[0]+' '+(x[1]*100).toFixed(0)+'%').join(', '))}
document.getElementById('f').onsubmit=e=>{e.preventDefault();const t=q.value.trim();if(t){q.value='';ask(t)}};
add('Hello! Ask me about fees, exams, attendance, hostel, library, scholarships, placements, certificates, timetable, IT support or transport.','b');
['how do I pay my semester fee online','whn is the hal ticket available','minimum attendance needed for exams','which companies visit for placements','tell me a joke'].forEach(s=>{const c=document.createElement('span');c.textContent=s;c.onclick=()=>ask(s);document.getElementById('chips').appendChild(c)});
</script></body></html>"""

@app.get("/")
def index(): return render_template_string(PAGE)

@app.post("/ask")
def ask(): return jsonify(bot.ask((request.get_json(silent=True) or {}).get("q", "")))

if __name__ == "__main__": app.run(debug=False)
