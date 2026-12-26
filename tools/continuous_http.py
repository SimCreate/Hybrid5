"""Check interleaved authenticated SSE on an idle loopback Hybrid5 service."""
import json
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPConnection
from pathlib import Path
from threading import Event
from time import monotonic

def stream(number, ready):
    text = ["List all the integers from 1 through 400 separated by spaces. Only numbers, no commentary.",
            "List all the integers from 700 through 765 separated by spaces. Only numbers, no commentary."][number]
    message = "Here is unrelated context. " + ("example data. " if number else "reference line. ") * 400
    payload=dict(model="deepseek-v4.1-flash-1214",messages=[dict(role='user', content=message+'\n'+text)],
                 stream=True,temperature=0,enable_thinking=False,max_tokens=256000)
    key=(Path.home()/'.config/hybrid5/api-key').read_text().strip()
    conn=HTTPConnection('127.0.0.1',8080,timeout=90)
    try:
        start=monotonic()
        conn.request('POST','/v1/chat/completions',json.dumps(payload),
                     {'Content-Type':'application/json','Authorization':'Bearer '+key})
        r=conn.getresponse()
        assert r.status==200
        times=[];pieces=[];finish=None
        for raw in r:
            if not raw.startswith(b'data: '):continue
            if raw.strip()==b'data: [DONE]':break
            packet=json.loads(raw[6:])
            assert 'error' not in packet
            item=packet['choices'][0]
            token=item['delta'].get('content','')
            if token:
                pieces.append(token)
                times.append(monotonic())
                if not number and len(times)==20:ready.set()
            finish=item.get('finish_reason') or finish
            if len(times)>3000:raise RuntimeError("unexpected long answer")
        else:raise RuntimeError("SSE incomplete")
        import re
        numbers=list(map(int,re.findall(r'[0-9]+',''.join(pieces))))
        expected=list(range(700,766)) if number else list(range(1,401))
        print(json.dumps(dict(stream=number,events=len(times),ttft=round(times[0]-start,3),
                              seconds=round(times[-1]-start,3),finish=finish,correct=numbers==expected)),flush=True)
        assert finish=='stop' and numbers==expected
        return times
    finally:conn.close()

if __name__=='__main__':
    signal=Event()
    with ThreadPoolExecutor(2) as pool:
        task=pool.submit(stream,0,signal)
        assert signal.wait(60)
        b=stream(1,signal)
        a=task.result()
        during=sum(b[0]<t<b[-1] for t in a)
        assert a[0]<b[0]<a[-1] and during>0
        print("SSE PASS, first stream events during second:",during)
