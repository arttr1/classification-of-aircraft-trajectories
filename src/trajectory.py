"""Flight-level quality checks. All physical quantities use SI units internally."""
from __future__ import annotations
import argparse, collections, csv, hashlib, json
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path
import ijson
import numpy as np

@dataclass
class Config:
    min_points: int = 30
    min_duration_s: float = 300
    min_distance_m: float = 10000
    max_gap_s: float = 300
    complete_only: bool = False
    endpoint_height_m: float = 1000
    max_speed_mps: float = 400
    max_vertical_mps: float = 80
    spike_residual_m: float = 1000
    spike_ratio: float = 3
    saw_turn_deg: float = 35
    saw_min_count: int = 4
    speed_disagreement_mps: float = 100


def load_tracks(path):
    """Stream JSON parsing; retain one source file, group by flight identity."""
    groups=collections.defaultdict(list)
    with Path(path).open('rb') as f:
        first=f.read(4096).lstrip()[:1].decode('ascii')
        f.seek(0)
        if first == '[':
            records=ijson.items(f, 'item', use_float=True)
            for row in records:
                key=(str(row.get('id','')),str(row.get('origin_time','')))
                groups[key].append(row)
        elif first == '{':
            for outer_id, records in ijson.kvitems(f, '', use_float=True):
                if not isinstance(records,list):raise ValueError('Expected flight-id -> list of points')
                for row in records:
                    key=(str(row.get('id',outer_id)),str(row.get('origin_time','')))
                    groups[key].append(row)
        else:raise ValueError('Expected JSON array or object')
    return groups


def distance(lat1,lon1,lat2,lon2):
    a,b=np.radians(lat1),np.radians(lat2)
    da=b-a; dl=np.radians(lon2-lon1)
    q=np.sin(da/2)**2+np.cos(a)*np.cos(b)*np.sin(dl/2)**2
    return 6371008.8*2*np.arcsin(np.sqrt(np.clip(q,0,1)))


def bearing(lat1,lon1,lat2,lon2):
    a,b=np.radians(lat1),np.radians(lat2); dl=np.radians(lon2-lon1)
    return np.degrees(np.arctan2(np.sin(dl)*np.cos(b),np.cos(a)*np.sin(b)-np.sin(a)*np.cos(b)*np.cos(dl)))


def optional_number(value):
    try:
        n=float(value)
        return n if np.isfinite(n) else 0.0
    except (ValueError,TypeError):return 0.0


def analyze(rows, config=None):
    c=config or Config(); valid=[]; invalid=0
    for r in rows:
        try:
            t=datetime.fromisoformat(r['time']); lat=float(r['latitude']); lon=float(r['longitude']); h=float(r['altitude_Ft'])*.3048
            if not np.isfinite([lat,lon,h]).all() or not (-90<=lat<=90 and -180<=lon<=180):raise ValueError()
            valid.append((t,lat,lon,h,r))
        except (KeyError,TypeError,ValueError):invalid+=1
    valid.sort(key=lambda x:x[0]); unique=[]; duplicates=0; conflicts=0
    for v in valid:
        if unique and v[0]==unique[-1][0]:
            duplicates+=1
            if v[1:4]!=unique[-1][1:4]:conflicts+=1
        else:unique.append(v)
    f=dict(n_points=len(unique),invalid_points=invalid,duplicate_points=duplicates,conflicting_times=conflicts)
    if len(unique)<3:
        return dict(features=f,rejected=['too_few_points'],reasons=[],prediction=1,points=[],rows=[v[4] for v in unique])
    t=np.array([(v[0]-unique[0][0]).total_seconds() for v in unique]); lat,lon,h=np.array([v[1:4] for v in unique]).T
    dt=np.diff(t); ds=distance(lat[:-1],lon[:-1],lat[1:],lon[1:]); speed=ds/dt; vz=np.diff(h)/dt
    b=bearing(lat[:-1],lon[:-1],lat[1:],lon[1:]); turn=(np.diff(b)+180)%360-180
    short=(dt[:-1]<=60)&(dt[1:]<=60)&(ds[:-1]>100)&(ds[1:]>100)
    ratio=(ds[:-1]+ds[1:])/np.maximum(distance(lat[:-2],lon[:-2],lat[2:],lon[2:]),1)
    w=dt[:-1]/(dt[:-1]+dt[1:]); ilat=lat[:-2]+w*(lat[2:]-lat[:-2]); ilon=lon[:-2]+w*((lon[2:]-lon[:-2]+180)%360-180)
    residual=distance(lat[1:-1],lon[1:-1],ilat,ilon)
    spikes=short&(ratio>c.spike_ratio)&(residual>c.spike_residual_m)
    sharp=short&(np.abs(turn)>c.saw_turn_deg)
    alternating=sharp[:-1]&sharp[1:]&(turn[:-1]*turn[1:]<0)
    reported=np.array([optional_number(v[4].get('groundSpeed_Kts'))*.514444 for v in unique]); mismatch=np.abs(speed-(reported[:-1]+reported[1:])/2)
    mismatch_valid=(dt<=60)&(reported[:-1]>30)&(reported[1:]>30)
    maxrun=run=0
    for a in alternating:
        run=run+1 if a else 0; maxrun=max(maxrun,run)
    f.update(duration_s=float(t[-1]),distance_km=float(ds.sum()/1000),max_gap_s=float(dt.max()),median_dt_s=float(np.median(dt)),start_height_m=float(h[0]),end_height_m=float(h[-1]),max_speed_mps=float(speed.max()),speed_p99=float(np.percentile(speed,99)),max_vertical_mps=float(np.abs(vz).max()),spike_count=int(spikes.sum()),saw_count=int(alternating.sum()),saw_run=int(maxrun),sharp_fraction=float(sharp.mean()),mismatch_fraction=float(((mismatch>c.speed_disagreement_mps)&mismatch_valid).sum()/max(mismatch_valid.sum(),1)),residual_p99=float(np.percentile(residual[short],99)) if short.any() else 0)
    reject=[]
    for test,name in [(len(unique)<c.min_points,'too_few_points'),(t[-1]<c.min_duration_s,'too_short_duration'),(ds.sum()<c.min_distance_m,'too_short_distance'),(dt.max()>c.max_gap_s,'large_gap'),(invalid>0,'invalid_values'),(conflicts>0,'conflicting_timestamps'),(not unique[0][4].get('id'),'missing_id'),(c.complete_only and max(h[0],h[-1])>=c.endpoint_height_m,'endpoints_above_limit')]:
        if test:reject.append(name)
    reasons=[]
    for test,name in [(speed.max()>c.max_speed_mps,'speed'),(np.abs(vz).max()>c.max_vertical_mps,'vertical_jump'),(spikes.any(),'return_spike'),(maxrun>=c.saw_min_count and f['mismatch_fraction']>.05,'sawtooth_with_speed_mismatch')]:
        if test:reasons.append(name)
    indices=set((np.where(spikes)[0]+1).tolist())
    indices.update((np.where(speed>c.max_speed_mps)[0]+1).tolist())
    return dict(features=f,rejected=reject,reasons=reasons,prediction=int(bool(reasons)),points=sorted(indices),rows=[v[4] for v in unique])


class JsonArrayWriter:
    def __init__(self,path): self.f=Path(path).open('w');self.f.write('[');self.n=0
    def add(self,rows):
        for r in rows:
            if self.n:self.f.write(',\n')
            self.f.write(json.dumps(r,ensure_ascii=False,allow_nan=False));self.n+=1
    def close(self):self.f.write(']\n');self.f.close()


def process(data_dir='data/alltracks', output='outputs', config=None, predictor=None):
    c=config or Config(); out=Path(output);out.mkdir(parents=True,exist_ok=True)
    writers={k:JsonArrayWriter(out/f'{k}.json') for k in ['correct','incorrect','rejected']}
    summary=[]; manifest=[]; gallery=collections.defaultdict(list)
    try:
        for path in sorted(Path(data_dir).glob('*.json')):
            counts=collections.Counter()
            digest=hashlib.sha256()
            with path.open('rb') as f:
                for block in iter(lambda:f.read(1024*1024),b''):digest.update(block)
            groups=load_tracks(path)
            for key,rows in groups.items():
                result=analyze(rows,c)
                if predictor is not None and not result['rejected']:
                    score=predictor(result['rows'])
                    result['features']['model_score']=score
                    if score>=predictor.threshold:
                        result['prediction']=1;result['reasons'].append('gpu_window_classifier')
                category='rejected' if result['rejected'] else ('incorrect' if result['prediction'] else 'correct')
                # Preserve original point records; deterministic chronological ordering.
                writers[category].add(sorted(rows,key=lambda r:str(r.get('time',''))))
                counts[category]+=1
                f=result['features']; summary.append(dict(source=path.name,id=key[0],origin_time=key[1],category=category,reasons=';'.join(result['reasons']),rejection=';'.join(result['rejected']),**f))
                if category!='rejected' and len(gallery[category])<8:
                    gallery[category].append(dict(source=path.name,id=key[0],**result))
            manifest.append(dict(source=path.name,sha256=digest.hexdigest(),points=sum(map(len,groups.values())),tracks=len(groups),**counts))
            print(path.name,dict(counts),flush=True)
            del groups
    finally:
        for w in writers.values():w.close()
    fields=list(dict.fromkeys(k for r in summary for k in r))
    with (out/'track_summary.csv').open('w') as f:
        w=csv.DictWriter(f,fields);w.writeheader();w.writerows(summary)
    (out/'manifest.json').write_text(json.dumps(dict(classifier='hybrid_gpu' if predictor else 'rules',model_threshold=predictor.threshold if predictor else None,config=asdict(c),files=manifest,output_points={k:w.n for k,w in writers.items()}),indent=2))
    (out/'gallery.json').write_text(json.dumps(gallery,ensure_ascii=False))
    return summary

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',default='data/alltracks');p.add_argument('--output',default='outputs');p.add_argument('--complete-only',action='store_true');a=p.parse_args()
    process(a.data,a.output,Config(complete_only=a.complete_only))
