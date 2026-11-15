"""Colab-only GPU experiment. Refuses to train without CUDA."""
import copy, json, random
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import classification_report, confusion_matrix, balanced_accuracy_score
from trajectory import load_tracks, analyze
from experiment import FEATURES, vector

SEED=42

def windows(rows):
    if len(rows)<8:return np.empty((0,len(FEATURES)),dtype=np.float32)
    starts=np.unique(np.linspace(0,len(rows)-8,min(24,len(rows)-7),dtype=int))
    return np.array([vector(rows[s:s+8]) for s in starts],dtype=np.float32)

def network():return nn.Sequential(nn.Linear(len(FEATURES),48),nn.ReLU(),nn.Dropout(.15),nn.Linear(48,24),nn.ReLU(),nn.Linear(24,1))

class Predictor:
    def __init__(self,model,mean,scale,threshold):
        self.model=model.eval();self.mean=mean;self.scale=scale;self.threshold=threshold
    def score_features(self,x):
        with torch.no_grad():
            xx=torch.as_tensor((np.log1p(np.maximum(x,0))-self.mean)/self.scale,device='cuda',dtype=torch.float32)
            return torch.sigmoid(self.model(xx)).flatten().cpu().numpy()
    def __call__(self,rows):
        x=windows(rows)
        if not len(x):return 0.0
        return float(np.quantile(self.score_features(x),.9))


def run(output='outputs/colab'):
    if not torch.cuda.is_available():raise RuntimeError('Нужна GPU-сессия Colab: Среда выполнения → Сменить среду выполнения → T4 GPU')
    random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED);torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
    out=Path(output);out.mkdir(parents=True,exist_ok=True)
    records=[];xs=[];ys=[];group=[];owners=[];excluded=[]
    for label,name in [(0,'CorrectData'),(1,'DefectedData')]:
        for key,rows in load_tracks(f'data/examples/{name}.json').items():
            a=analyze(rows);x=windows(a['rows'])
            if not len(x):excluded.append(dict(id=key[0],source=name,n_points=a['features']['n_points']));continue
            owner=len(records);records.append(dict(id=key[0],source=name,label=label,rules=a['prediction']))
            xs.extend(x);ys.extend([label]*len(x));group.extend([key[0]]*len(x));owners.extend([owner]*len(x))
    X=np.array(xs);y=np.array(ys);g=np.array(group);owners=np.array(owners)
    trval,te=next(StratifiedGroupKFold(5,shuffle=True,random_state=SEED).split(X,y,g))
    tr0,va0=next(StratifiedGroupKFold(4,shuffle=True,random_state=SEED+1).split(X[trval],y[trval],g[trval]))
    tr,va=trval[tr0],trval[va0]
    assert not(set(g[tr])&set(g[va]) or set(g[tr])&set(g[te]) or set(g[va])&set(g[te]))
    z=np.log1p(np.maximum(X,0));mean=z[tr].mean(0);scale=z[tr].std(0);scale[scale<1e-6]=1
    xt=torch.as_tensor((z-mean)/scale,device='cuda',dtype=torch.float32);yt=torch.as_tensor(y,device='cuda',dtype=torch.float32)
    # Each flight has equal contribution; class weights balance total class weight.
    counts=pd.Series(g[tr]).value_counts();w=np.array([1/counts[v] for v in g[tr]])
    for lab in [0,1]:w[y[tr]==lab]/=w[y[tr]==lab].sum()
    w=w/w.mean();wt=torch.as_tensor(w,device='cuda',dtype=torch.float32)
    model=network().cuda();opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.001)
    lossfun=nn.BCEWithLogitsLoss(reduction='none');history=[];best=None;bestloss=float('inf');patience=0
    trainids=torch.as_tensor(tr,device='cuda');validids=torch.as_tensor(va,device='cuda')
    for epoch in range(1,101):
        model.train();total=0
        order=torch.randperm(len(tr),device='cuda')
        for batch in order.split(512):
            ix=trainids[batch];opt.zero_grad();loss=(lossfun(model(xt[ix]).flatten(),yt[ix])*wt[batch]).mean();loss.backward();opt.step();total+=float(loss.detach())*len(batch)
        model.eval()
        with torch.no_grad():vl=float(lossfun(model(xt[validids]).flatten(),yt[validids]).mean())
        history.append(dict(epoch=epoch,train_loss=total/len(tr),validation_loss=vl))
        if vl<bestloss-1e-5:bestloss=vl;best=copy.deepcopy(model.state_dict());patience=0
        else:patience+=1
        if epoch%10==0:print(history[-1],flush=True)
        if patience>=12:break
    model.load_state_dict(best);predictor=Predictor(model,mean,scale,.5)
    with torch.no_grad():prob=torch.sigmoid(model(xt)).flatten().cpu().numpy()
    def aggregate(indices):
        return [dict(**records[o],score=float(np.quantile(prob[indices[owners[indices]==o]],.9))) for o in np.unique(owners[indices])]
    val=aggregate(va);test=aggregate(te)
    # Select hybrid operating threshold on validation flights only; rules are fixed.
    thresholds=np.linspace(.05,.95,91)
    scores=[balanced_accuracy_score([r['label'] for r in val],[int(r['rules'] or r['score']>=t) for r in val]) for t in thresholds]
    threshold=float(thresholds[int(np.argmax(scores))]);predictor.threshold=threshold
    for r in test:r['prediction']=int(r['rules'] or r['score']>=threshold)
    truth=[r['label'] for r in test];pred=[r['prediction'] for r in test]
    metrics=dict(device=torch.cuda.get_device_name(0),torch_version=torch.__version__,seed=SEED,threshold=threshold,aggregation='90th percentile of up to 24 evenly spaced 8-point windows',confusion_matrix=confusion_matrix(truth,pred,labels=[0,1]).tolist(),report=classification_report(truth,pred,target_names=['correct','incorrect'],output_dict=True,zero_division=0),balanced_accuracy=balanced_accuracy_score(truth,pred),n_train_groups=len(set(g[tr])),n_validation_groups=len(set(g[va])),n_test_groups=len(set(g[te])),excluded_short_examples=len(excluded),epochs=len(history),rules_confusion_same_test=confusion_matrix(truth,[r['rules'] for r in test],labels=[0,1]).tolist())
    (out/'metrics.json').write_text(json.dumps(metrics,indent=2));pd.DataFrame(test).to_csv(out/'test_predictions.csv',index=False)
    pd.DataFrame(history).to_csv(out/'history.csv',index=False)
    (out/'split.json').write_text(json.dumps({name:sorted(set(g[ix])) for name,ix in [('train',tr),('validation',va),('test',te)]},indent=2))
    (out/'excluded_examples.json').write_text(json.dumps(excluded,indent=2))
    torch.save(dict(state_dict={k:v.cpu() for k,v in best.items()},mean=mean.tolist(),scale=scale.tolist(),threshold=threshold,features=FEATURES),out/'gpu_model.pt')
    print(json.dumps(metrics,indent=2));return predictor
