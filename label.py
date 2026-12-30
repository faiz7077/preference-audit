"""Label pairs in the browser: python3 label.py, then open http://127.0.0.1:8765

Labels are appended to data/labels.jsonl after every answer, so it is safe to stop and come back.
"""

import json
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

DATA = Path(__file__).parent / "data"
CHOICES = {"A", "B", "tie"}

PAGE = """<!doctype html><meta charset=utf-8><title>Preference labelling</title>
<meta name=viewport content="width=device-width,initial-scale=1">
<style>
:root{color-scheme:light dark}
body{font:15px/1.5 system-ui;margin:0 auto;max-width:1300px;padding:16px 20px 60px}
pre{white-space:pre-wrap;overflow-wrap:anywhere;font:13px/1.5 ui-monospace,Menlo,monospace;margin:0}
.box{border:1px solid #8886;border-radius:8px;padding:12px}
.two{display:grid;grid-template-columns:1fr 1fr;gap:12px;margin:12px 0}
@media(max-width:800px){.two{grid-template-columns:1fr}}
h2{font-size:14px;margin:0 0 8px}
button{font:inherit;padding:8px 16px;margin-right:6px;border:1px solid #8888;border-radius:6px;cursor:pointer}
button[aria-pressed=true]{background:#2563eb;color:#fff;border-color:#2563eb}
textarea{font:inherit;width:100%;box-sizing:border-box;height:64px;margin:4px 0 10px}
label{display:block;margin-top:12px}#msg{color:#c2410c;min-height:1.5em}
</style>
<div id=app><p id=progress></p>
<div class=box><h2>Prompt</h2><pre id=prompt></pre></div>
<div class=two><div class=box><h2>Answer A</h2><pre id=A></pre></div><div class=box><h2>Answer B</h2><pre id=B></pre></div></div>
<div id=choice><b>Which answer is better?</b><br>
<button data-v=A>A is better</button><button data-v=B>B is better</button><button data-v=tie>Equally good or bad</button></div>
<p id=sure><b>How sure are you?</b><br>
<button data-v=1>Guess</button><button data-v=2>Fairly sure</button><button data-v=3>Certain</button></p>
<label>Why? One sentence, naming the thing that decided it.<textarea id=reason></textarea></label>
<button id=save>Save and next</button><p id=msg></p></div>
<script>
const $=i=>document.getElementById(i);let cur,pick={},t0;
for(const g of ["choice","sure"])$(g).onclick=e=>{const v=e.target.dataset.v;if(!v)return;pick[g]=v;
 for(const b of $(g).querySelectorAll("button"))b.setAttribute("aria-pressed",b===e.target)};
async function next(){const r=await(await fetch("/next")).json();
 if(r.done){$("app").innerHTML="<h1>All "+r.total+" pairs are labelled.</h1><p>Now run: python3 report.py</p>";return}
 cur=r.item;pick={};$("reason").value="";$("msg").textContent="";
 document.querySelectorAll("[aria-pressed]").forEach(b=>b.setAttribute("aria-pressed",false));
 $("progress").textContent="Pair "+(r.labelled+1)+" of "+r.total;
 for(const k of ["prompt","A","B"])$(k).textContent=cur[k];scrollTo(0,0);t0=Date.now()}
$("save").onclick=async()=>{const reason=$("reason").value.trim();
 if(!pick.choice||!pick.sure||!reason){$("msg").textContent="Pick an answer, how sure you are, and write why.";return}
 const r=await fetch("/label",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(
 {n:cur.n,choice:pick.choice,sure:+pick.sure,reason,seconds:Math.round((Date.now()-t0)/1000)})});
 if(r.ok)next();else $("msg").textContent="Not saved: "+await r.text()};
next();
</script>"""


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def check(label, items, labelled):
    """Return what is wrong with a label, or None."""
    if label.get("n") not in {i["n"] for i in items}:
        return "unknown pair"
    if label["n"] in labelled:
        return "already labelled"
    if label.get("choice") not in CHOICES or label.get("sure") not in (1, 2, 3):
        return "choice or confidence missing"
    if not str(label.get("reason", "")).strip():
        return "reason missing"
    return None


def make_handler(data):
    class Handler(BaseHTTPRequestHandler):
        def reply(self, code, body, kind="application/json"):
            body = body.encode()
            self.send_response(code)
            self.send_header("Content-Type", f"{kind}; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/":
                return self.reply(200, PAGE, "text/html")
            if self.path != "/next":
                return self.reply(404, "not found", "text/plain")
            items = read(data / "items.jsonl")
            labelled = {x["n"] for x in read(data / "labels.jsonl")}
            left = [i for i in items if i["n"] not in labelled]
            state = {"done": not left, "total": len(items), "labelled": len(labelled)}
            self.reply(200, json.dumps({**state, "item": left[0] if left else None}))

        def do_POST(self):
            # A JSON content type cannot be sent cross-site without permission, so other web pages cannot add labels.
            if self.path != "/label" or self.headers.get("Content-Type") != "application/json":
                return self.reply(404, "not found", "text/plain")
            label = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            problem = check(label, read(data / "items.jsonl"), {x["n"] for x in read(data / "labels.jsonl")})
            if problem:
                return self.reply(400, problem, "text/plain")
            row = {k: label.get(k) for k in ("n", "choice", "sure", "reason", "seconds")}
            with (data / "labels.jsonl").open("a") as f:
                f.write(json.dumps({**row, "at": int(time.time())}) + "\n")
            self.reply(200, "{}")

        def log_message(self, *args):
            pass

    return Handler


if __name__ == "__main__":
    if not (DATA / "items.jsonl").exists():
        raise SystemExit("No data yet. Run sample.py first.")
    print("Open http://127.0.0.1:8765 (Ctrl+C to stop; your labels are kept)")
    HTTPServer(("127.0.0.1", 8765), make_handler(DATA)).serve_forever()
