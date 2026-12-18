"""Lightweight image classifier with explicit demo/real-data provenance."""
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors
import joblib, json, argparse
from generate_data import LABELS, sample
ROOT=Path(__file__).resolve().parent
MAPPING={'cardboard':'paper','paper':'paper','food organics':'organic','vegetation':'organic','glass':'glass','metal':'metal','plastic':'plastic','miscellaneous trash':'reject','textile trash':'reject'}
def features(im):
    a=np.asarray(ImageOps.fit(im.convert('RGB'),(48,48)),dtype=np.float32)/255
    # RGB distribution, block statistics and gradient orientation descriptors
    out=[]
    for k in range(3):
        out.extend(np.histogram(a[:,:,k],bins=12,range=(0,1))[0]/2304)
    gray=a.mean(axis=2); gy,gx=np.gradient(gray)
    ang=(np.arctan2(gy,gx)+np.pi)%(np.pi); mag=np.hypot(gx,gy)
    for y in range(0,48,12):
        for x in range(0,48,12):
            z=a[y:y+12,x:x+12]
            out.extend(z.mean((0,1)));out.extend(z.std((0,1)))
            hist=np.histogram(ang[y:y+12,x:x+12],bins=8,range=(0,np.pi),weights=mag[y:y+12,x:x+12])[0]
            out.extend(hist/(hist.sum()+1e-8))
    return np.array(out,dtype=np.float32)
def train(data=None):
    X=[]; Y=[]
    if data:
        for p in sorted(Path(data).rglob('*')):
            label=MAPPING.get(p.parent.name.lower(),p.parent.name.lower())
            if p.suffix.lower() in ('.jpg','.jpeg','.png') and label in LABELS:
                with Image.open(p) as im: X.append(features(im));Y.append(label)
        if set(Y)!=set(LABELS) or min(Y.count(l) for l in LABELS)<10: raise ValueError('Require at least 10 images per class, all six classes.')
        mode='real_user_supplied'
    else:
        for i,label in enumerate(LABELS):
            for j in range(100):
                X.append(features(sample(label,i*10000+j)));Y.append(label)
        mode='synthetic_demo'
    X=np.array(X); Y=np.array(Y)
    xtr,xte,ytr,yte=train_test_split(X,Y,test_size=.25,stratify=Y,random_state=42)
    clf=RandomForestClassifier(n_estimators=120,random_state=42,n_jobs=2,class_weight='balanced')
    clf.fit(xtr,ytr)
    nn=NearestNeighbors(n_neighbors=2).fit(xtr)
    threshold=float(np.quantile(nn.kneighbors(xtr)[0][:,1],.99)*1.5)
    pr=clf.predict(xte)
    metrics={'mode':mode,'samples':len(Y),'train':len(ytr),'test':len(yte),'accuracy':float(accuracy_score(yte,pr)),
    'classification_report':classification_report(yte,pr,labels=list(LABELS),output_dict=True,zero_division=0),
    'confusion_matrix':confusion_matrix(yte,pr,labels=list(LABELS)).tolist(),'labels':list(LABELS),
    'note':'Synthetic holdout is not evidence of field performance.' if not data else 'Random stratified split; independently validate by site/device and remove near duplicates before deployment.'}
    (ROOT/'artifacts').mkdir(exist_ok=True)
    joblib.dump({'classifier':clf,'neighbors':nn,'distance_threshold':threshold,'mode':mode},ROOT/'artifacts/model.joblib',compress=3)
    (ROOT/'artifacts/metrics.json').write_text(json.dumps(metrics,indent=2))
    return metrics
def predict(im,bundle):
    f=features(im).reshape(1,-1)
    clf=bundle['classifier']; p=clf.predict_proba(f)[0]
    i=int(np.argmax(p)); score=float(p[i])
    distance=float(bundle['neighbors'].kneighbors(f,n_neighbors=1)[0][0,0])
    accepted=score>=.65 and distance<=bundle['distance_threshold']
    return {'label':str(clf.classes_[i]) if accepted else 'unknown','candidate':str(clf.classes_[i]),'score':round(score,4),'accepted':bool(accepted),'mode':bundle['mode'],'distance':round(distance,3)}
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--data');a=ap.parse_args()
    m=train(a.data);print(json.dumps({k:m[k] for k in ('mode','samples','train','test','accuracy')},indent=2))
