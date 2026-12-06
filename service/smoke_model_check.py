import argparse,json,time,csv,io
from urllib.request import Request,urlopen
parser=argparse.ArgumentParser()
parser.add_argument('--url',default='http://127.0.0.1:8765')
base=parser.parse_args().url.rstrip('/')
def get(path):
    with urlopen(base+path,timeout=30) as response:return response.read()
health=json.loads(get('/api/health'))
assert 'klue-v3-experiment-e' in health['model_path']
assert health['training_reviews']==30366 and health['schema_version']==3
assert health['aspects']==['성능·버그','플레이','콘텐츠','스토리·연출','운영']
assert 'neutral' not in health['labels']
html=get('/').decode('utf-8-sig')
assert '5개 항목' in html and 'value="neutral"' not in html
payload=json.dumps({'mode':'text','text':'전투는 재미있지만 조작은 불편해요. 반복 퀘스트가 많아서 후반 콘텐츠는 지루해요. 음악과 스토리는 훌륭하고 그래픽도 예뻐요. 프레임이 떨어지고 저장할 때 튕겨요. 서버가 자꾸 끊기는데 문의에 답도 없어요.'},ensure_ascii=False).encode()
with urlopen(Request(base+'/api/jobs',data=payload,headers={'Content-Type':'application/json'}),timeout=30) as response:
    job_id=json.load(response)['id']
for _ in range(240):
    job=json.loads(get('/api/jobs/'+job_id))
    if job['status'] in ('completed','failed'):break
    time.sleep(.5)
assert job['status']=='completed',job
result=job['result']
assert len(result['categories'])==5
assert set(result['reviews'][0]['aspects'])==set(health['aspects'])
for category in result['categories']:
    assert 'neutral' not in category
    assert not category['mentioned'] or abs(sum(category['ratios'].values())-100)<.03
for item in result['reviews'][0]['aspects'].values():
    assert item['label'] in health['labels']
    if item['label']=='mixed':assert item['evidence']
export=list(csv.DictReader(io.StringIO(get('/api/export/'+job_id).decode('utf-8-sig'))))
assert len(export)==5 and all(r['label'] in health['labels'] for r in export)
assert {r['aspect'] for r in export}==set(health['aspects'])
print(json.dumps({'passed':True,'model':result['model'],'device':result['device'],'predictions':{a:v['label'] for a,v in result['reviews'][0]['aspects'].items()},'csv_rows':len(export)},ensure_ascii=False,indent=2))
