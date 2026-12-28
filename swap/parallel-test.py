"""Test four concurrent requests using available slots on the active local model."""
import concurrent.futures
import json
import re
import time
import urllib.request

def get(path):
    with urllib.request.urlopen("http://127.0.0.1:18000"+path,timeout=5) as r:
        return r.read().decode()

def counters():
    return {k:float(v) for k,v in re.findall(
        r'^vllm:num_requests_(running|waiting)\{[^}]*\} (\S+)',get('/metrics'),re.M)}

model=json.loads(get('/v1/models'))['data'][0]
print(model['id'],model['max_model_len'],flush=True)
assert model['max_model_len']==131072
initial=counters()
assert initial['waiting']==0 and initial['running']<4,'Model busy'
slots=4-int(initial['running'])
print('already running',initial['running'],'test requests',slots)

def test(i):
    payload=dict(model=model['id'],messages=[dict(role='user',content=
        f'Count in words from {i} to 100. Write one number per line.')],
        max_tokens=128,temperature=0)
    req=urllib.request.Request('http://127.0.0.1:8000/v1/chat/completions',
        data=json.dumps(payload).encode(),headers={'Content-Type':'application/json'})
    with urllib.request.urlopen(req,timeout=180) as r:
        reply=json.load(r)
        assert reply['model']==model['id']
        return reply['usage']['completion_tokens']

peak=0
with concurrent.futures.ThreadPoolExecutor(4) as pool:
    jobs=[pool.submit(test,i) for i in range(1,slots+1)]
    while not all(job.done() for job in jobs):
        peak=max(peak,counters()['running'])
        time.sleep(0.1)
    results=[job.result() for job in jobs]
print('peak running',peak,'completion tokens',results)
assert peak==4 and min(results)>0
