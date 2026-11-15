"""Evaluate frozen kinematic rules and a length-controlled window model."""
import collections, json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import confusion_matrix, classification_report, balanced_accuracy_score
from trajectory import load_tracks, analyze

FEATURES=['max_speed_mps','speed_p99','max_vertical_mps','spike_count','saw_count','saw_run','sharp_fraction','mismatch_fraction','residual_p99']

def vector(rows):
    f=analyze(rows)['features']
    return [f.get(k,0) for k in FEATURES]

def run():
    examples=[];X=[];y=[];groups=[];window_info=[]
    for label,name in [(0,'CorrectData'),(1,'DefectedData')]:
        for key,rows in load_tracks(f'data/examples/{name}.json').items():
            r=analyze(rows);examples.append(dict(source=name,id=key[0],label=label,prediction=r['prediction'],**r['features']))
            rr=r['rows']
            # Each group has total weight one regardless of source track length.
            starts=np.unique(np.linspace(0,len(rr)-8,min(24,max(0,len(rr)-7)),dtype=int)) if len(rr)>=8 else []
            for start in starts:
                X.append(vector(rr[start:start+8]));y.append(label);groups.append(key[0]);window_info.append(dict(id=key[0],source=name,start=int(start)))
    pd.DataFrame(examples).to_csv('outputs/labeled_predictions.csv',index=False)
    X=np.array(X); y=np.array(y); groups=np.array(groups)
    # Split by flight id, including ids that occur in both source files.
    splitter=StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=42)
    train,test=next(splitter.split(X,y,groups))
    counts=collections.Counter(groups[train]);weights=np.array([1/counts[g] for g in groups[train]])
    model=RandomForestClassifier(n_estimators=200,max_depth=8,min_samples_leaf=3,class_weight='balanced',random_state=42,n_jobs=2)
    model.fit(X[train],y[train],sample_weight=weights)
    pred=model.predict(X[test])
    rules_y=[r['label'] for r in examples];rules_p=[r['prediction'] for r in examples]
    def metrics(a,b):return dict(confusion_matrix=confusion_matrix(a,b,labels=[0,1]).tolist(),report=classification_report(a,b,labels=[0,1],target_names=['correct','incorrect'],output_dict=True,zero_division=0),balanced_accuracy=balanced_accuracy_score(a,b))
    result=dict(positive_class='incorrect (1)',rules=metrics(rules_y,rules_p),window_rf=metrics(y[test],pred),window_length=8,train_windows=len(train),test_windows=len(test),train_groups=len(set(groups[train])),test_groups=len(set(groups[test])),group_overlap=len(set(groups[train])&set(groups[test])),excluded_short_bad=sum(r['label']==1 and r['n_points']<8 for r in examples),feature_names=FEATURES,importance=dict(zip(FEATURES,model.feature_importances_.tolist())))
    # Equal-group-weighted window accuracy, guards against long flights dominating.
    frame=pd.DataFrame([dict(**window_info[i],label=int(y[i]),prediction=int(p)) for i,p in zip(test,pred)])
    frame.to_csv('outputs/window_test_predictions.csv',index=False)
    frame['hit']=frame.label==frame.prediction
    result['window_rf']['mean_group_accuracy']=float(frame.groupby('id').hit.mean().mean())
    Path('outputs/metrics.json').write_text(json.dumps(result,indent=2))
    Path('outputs/split.json').write_text(json.dumps(dict(train=sorted(set(groups[train])),test=sorted(set(groups[test]))),indent=2))
    # Portable inference: serialize the tree structures as JSON, no pickle loading.
    trees=[]
    for tree in model.estimators_:
        t=tree.tree_; val=t.value[:,0,:]; val=val/val.sum(axis=1,keepdims=True)
        trees.append(dict(left=t.children_left.tolist(),right=t.children_right.tolist(),feature=t.feature.tolist(),threshold=t.threshold.tolist(),probability=val.tolist()))
    Path('outputs/window_model.json').write_text(json.dumps(dict(features=FEATURES,window=8,threshold=.5,trees=trees)))
    print(json.dumps(result,indent=2))

if __name__=='__main__':run()
