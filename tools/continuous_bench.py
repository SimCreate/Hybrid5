"""Run against a private, idle Hybrid5 daemon. No production prompts or API keys."""
import argparse, hashlib, json, socket, statistics, time
from concurrent.futures import ThreadPoolExecutor
from threading import Event

def prompt(kind, size):
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(args.tokenizer)
    text = [
        "Write an extensive tutorial on operating systems scheduling and discuss all of the algorithms in detail. Include complete examples and code for each.\n",
        "Implement an immutable AVL tree in modern C++ with all operations, comments, a recursive verifier, tests and usage examples. Give full code.\n",
        "Explain the hydrologic cycle to a student. Describe every aspect of water transport in great detail and give many different examples.\n",
        "Provide 500 detailed tips for learning French with example sentences and their translations.\n",
    ][kind]
    pre = tok.encode("Reference notes for section %d. " % kind).ids
    end = tok.encode("<｜User｜>"+text+"<｜Assistant｜></think>").ids
    assert len(end)+1 <= size
    return [0]+(pre*size)[:size-1-len(end)]+end

def run(name, ids, count, temp=0.0, start=None, abort=0, cache=False, spec=True):
    raw = (json.dumps(dict(prompt_ids=ids, max_tokens=count, cache=cache, spec=spec,
        temperature=temp,seed=4123),separators=(',',':'))+'\n').encode()
    times, tokens = [], []
    with socket.create_connection(("127.0.0.1",args.port),timeout=240) as sock, sock.makefile("rb") as f:
        begin = time.monotonic()
        sock.sendall(raw)
        for line in f:
            row=json.loads(line)
            if row.get("done"): break
            assert 'token' in row, row
            tokens.append(row['token'])
            times.append(time.monotonic())
            if start and len(tokens)==10: start.set()
            if abort and len(tokens)>=abort:
                return None,times,tokens
        else: raise RuntimeError("incomplete stream: "+name)
    assert not abort, "stream ended before the client could cancel it"
    assert row['gen_tokens']==len(times) and row['prompt_tokens']==len(ids) and len(times)<=count
    assert (len(times)==count or tokens[-1]==1) and 1 not in tokens[:-1]
    rec=dict(name=name,n=len(ids),gen=len(times),rate=row['tok_s'],ttft=round(times[0]-begin,4),
             gap=round(max([b-a for a,b in zip(times,times[1:])] or [0]),4),
             sig=hashlib.sha256(str(tokens).encode()).hexdigest()[:16],
             batch=row.get('batch_size',1),packed=row.get('packed_steps',0),cache=row.get('cached_tokens',0))
    print(json.dumps(rec),flush=True)
    return rec,times,tokens

def solo():
    for k,size in enumerate((160,2048)):
        ids=prompt(k,size)
        speed=[]
        for j in range(4):
            rec,_,_=run('solo%d-%d'%(k,j),ids,384)
            if j: speed.append(rec['rate'])
        print('median',size,statistics.median(speed),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=['solo','mixed','long','refill','cancel','sample','burst','cache','reverse','limits','capacity','tiny'])
    p.add_argument('--tokenizer',required=True)
    p.add_argument('--port',type=int,default=19500)
    args=p.parse_args()
    if args.mode=='solo': solo()
    else:
        mode=args.mode
        sizes={'mixed':(2048,1579),'refill':(4029,720),'sample':(541,197),
               'long':(223857,10191),'cancel':(1600,580),'burst':(103,135),'cache':(650,2581),'reverse':(772,103445),
               'limits':(223857,10191),'capacity':(1407,612),'tiny':(656,120)}
        n,m=sizes[mode]
        a,b=prompt(0,n),prompt(1,m)
        event=Event()
        temp=.62 if mode=='sample' else 0.
        with ThreadPoolExecutor(5) as pool:
            if mode in ('cache','tiny'):
                one=pool.submit(run,'first',a,1024,0.,event)
                assert event.wait(30)
                second=run('fresh',b,64,cache=True)
                added=b+([201]* (3 if mode=='tiny' else 259))
                third=run('warm',added,96,cache=True)
                first=one.result()
                assert second[0]['packed'] and third[0]['packed'] and third[0]['cache']==len(b)
            elif mode=='capacity':
                # Full-lifetime reservations exceed the pool together. Neither
                # request should be truncated or touch the other slot's KV.
                one=pool.submit(run,'reserves all',a,1040000,0.,event,160)
                assert event.wait(30)
                second=run('waiting',b,60)
                first=one.result()
                assert second[0]['batch']==1 and second[0]['gen']==60
                assert second[1][0] > first[1][-1], 'the full reservation should prevent overlap'
            elif mode=='limits':
                one=pool.submit(run,'protected',a,256000,0.,event,560)
                assert event.wait(150)
                second=run('joins 256k',b,256000,abort=112)
                first=one.result()
                during=sum(second[1][0]<t<second[1][-1] for t in first[1])
                assert first[1][0]<second[1][0]<first[1][-1] and during>0
                print("first stream tokens during second",during)
            elif mode=='burst':
                from threading import Barrier
                gate=Barrier(4)
                def go(i):
                    ids=prompt(i,120)
                    gate.wait()
                    return run('burst'+str(i),ids,96+i*12)
                res=list(pool.map(go,range(4)))
                assert max(r['packed'] for r,_,_ in res)>0
            else:
                one=pool.submit(run,'first',a,94 if mode in ('sample','reverse') else 512,temp,event,0,False,mode!='sample')
                assert event.wait(150),'first stream not producing'
                two=pool.submit(run,'later',b,188 if mode!='sample' else 142,0.,None,19 if mode=='cancel' else 0,False,mode!='sample')
                second=two.result()
                if mode=='refill':third=run('refill',prompt(2,1097),84)
                first=one.result()
                if mode=='cancel':
                    assert first[0]['gen']==512 and first[0]['packed']>0
                else:
                    assert second[1][0]<first[1][-1] and second[0]['packed'] and first[0]['packed']
                    assert any(second[1][0]<t<second[1][-1] for t in first[1])
                    if mode=='reverse':assert first[1][-1]<second[1][-1]
                    if mode=='refill':assert third[0]['packed']>0
                    if mode=='sample':
                        assert first[2]==run('reference A',a,94,temp,spec=False)[2]
                        assert second[2]==run('reference B',b,142,spec=False)[2]
                    print('first stream tokens during second',sum(second[1][0]<t<second[1][-1] for t in first[1]))
        print(mode,'PASS')
