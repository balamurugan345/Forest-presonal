"""Conservative rejection calibration using class-held-out proxy models on TRAIN and VALIDATION only."""
from pathlib import Path
import json, copy, os
import numpy as np,pandas as pd,joblib
from sklearn.linear_model import LogisticRegression
from scipy.special import softmax
from sklearn.metrics import roc_auc_score
from forest_detective.recognizer import OpenSetRecognizer
from forest_detective.config import OpenSetConfig
from forest_detective.taxonomy import CAT_NON_BIO
from forest_detective import VERDICT_KNOWN, VERDICT_NOISE
ROOT=Path(__file__).resolve().parent;OUT=ROOT/'candidate_output';p=joblib.load(OUT/'cached_heads_candidate.joblib'); m=pd.read_csv(ROOT/'outputs/mlp128_training/split_manifest.csv');z=np.load(ROOT/'outputs/trained/embeddings_cache_v3.npz',allow_pickle=False);X=z['X_base'];A=z['X_tr_aug'];ai=z['aug_src'];sp=m.species_id.to_numpy(str);cat=m.biological_category.to_numpy(str);g=m.group_id.to_numpy(str);spl=m.split.to_numpy(str);forbidden=set(g[np.isin(spl,['test','test_unseen'])]);tr=np.where((spl=='train')&~np.isin(g,list(forbidden)))[0];va=np.where((spl=='val')&~np.isin(g,list(forbidden)))[0];bio_tr=tr[cat[tr]!=CAT_NON_BIO]; neg_tr=tr[cat[tr]==CAT_NON_BIO];bio_va=va[cat[va]!=CAT_NON_BIO];cc=p['category_clf'];ct=p['category_temp'];st=p['species_temp'];thr=p['category_min_conf'];categories=dict(zip(sp,cat));
def evidence(rec,sclf,idx):
 pc=softmax(np.log(np.clip(cc.predict_proba(X[idx]),1e-12,1))/ct,axis=1);ps=softmax(sclf.decision_function(X[idx])/st,axis=1); pp=rec.predict(X[idx]);
 for i,q in enumerate(pp):
  q.category_probs=dict(zip(cc.classes_,map(float,pc[i])));q.bio_category=str(cc.classes_[pc[i].argmax()]);q.category_confidence=float(pc[i].max());q.probs=dict(zip(sclf.classes_,map(float,ps[i])));q.top=str(sclf.classes_[ps[i].argmax()]);q.top_prob=float(ps[i].max())
 return pp
def arrays(pp,true,is_unknown):
 return np.array([[q.novelty,q.distances[q.top],q.top_prob,q.top_prob-sorted(q.probs.values())[-2],float(q.category_confidence>=thr and not(q.bio_category!=categories[q.top] and q.bio_category!=CAT_NON_BIO and q.category_confidence>=max(.45,thr) and q.category_confidence-q.category_probs[categories[q.top]]>=.10) and not(q.bio_category==CAT_NON_BIO and q.category_confidence>=.62) and not(q.bio_prob<.45 and (q.bio_category==CAT_NON_BIO or q.category_confidence<.65))),float(q.top==s),float(u)] for q,s,u in zip(pp,true,is_unknown)])
rng=np.random.default_rng(42);classes=np.unique(sp[bio_tr]);ordered=rng.permutation(classes);proxy=[]
for held in np.array_split(ordered,4):
 train=bio_tr[~np.isin(sp[bio_tr],held)];mask=np.isin(ai,train); xx=np.vstack([X[train],A[mask]]);yy=np.r_[sp[train],sp[ai[mask]]];sclf=LogisticRegression(C=1,class_weight='balanced',max_iter=1500,random_state=42).fit(xx,yy)
 rec=OpenSetRecognizer(OpenSetConfig(),modality='image',C=.5,pca_dims=64,use_cosine_hybrid=True,noise_max_bio_prob=.45,image_noise_max_bio_prob=.45).fit(X[train],sp[train],X[neg_tr],seed=42);pp=evidence(rec,sclf,bio_va);proxy.append(arrays(pp,sp[bio_va],np.isin(sp[bio_va],held)));print('proxy fold',len(held),flush=True)
prox=np.vstack(proxy); actual=arrays(evidence(p['image_rec'],p['species_clf'],bio_va),sp[bio_va],np.zeros(len(bio_va))); opts=[]
for novelty in np.linspace(.65,1.6,39):
 for prob in np.linspace(.5,.95,19):
  def hit(a):return (a[:,0]<=novelty)&(a[:,1]<=novelty)&(a[:,2]>=prob)&(a[:,3]>=.08)&(a[:,4]>0)
  a=hit(actual); b=hit(prox);u=prox[:,6]>0;far=float(b[u].mean());cov=float(a.mean());prec=float(actual[a,5].mean()) if a.any() else 0.;opts.append((far<=.10 and prec>=.95 and cov>=.25,cov,prec,far,float(novelty),float(prob)))
passing=[o for o in opts if o[0]]; chosen=max(passing,key=lambda o:(o[1],o[2],-o[3])) if passing else max([o for o in opts if o[1]>=.15],key=lambda o:(-o[3],o[2],o[1]));print('selected',chosen,flush=True)
q=copy.deepcopy(p);r=q['image_rec'];r.cfg.known_max_novelty=chosen[4];r.cfg.known_min_prob=chosen[5];r.cfg.new_min_novelty=max(chosen[4]+.10,1.1);r.cfg.image_new_min_novelty=r.cfg.new_min_novelty
res={}; nn=[]
for name,ix in [('known',np.where((spl=='test')&(cat!=CAT_NON_BIO))[0]),('unseen',np.where(spl=='test_unseen')[0]),('negative',np.where((spl=='test')&(cat==CAT_NON_BIO))[0])]:
 pp=evidence(r,q['species_clf'],ix);nov=np.array([x.novelty for x in pp]); nn.append(nov); pred=[r.decide(x,1.,species_categories=categories,category_min_conf=thr) for x in pp];accept=np.array([x.verdict==VERDICT_KNOWN for x in pred]);correct=np.array([x.top==s for x,s in zip(pred,sp[ix])]);res[name]={'n':len(ix),'confirmed_rate':float(accept.mean()),'confirmed_correct_rate':float(correct[accept].mean()) if accept.any() else None,'noise_rate':float(np.mean([x.verdict==VERDICT_NOISE for x in pred]))};
 if name=='known':
  per={}
  for species in ('purple_frog','asian_elephant','bengal_tiger','sambar','barking_deer','spotted_deer','leopard','dragonfly'):
   mask=sp[ix]==species
   if mask.any():
    pred_sp=q['species_clf'].predict(X[ix[mask]]);per[species]={'n':int(mask.sum()),'raw_correct':int((pred_sp==species).sum()),'confirmed_correct':int((correct&accept&mask).sum()),'confirmed_wrong':int((~correct&accept&mask).sum())}
  res['selected_species_regression']=per
res['novelty_auroc']=float(roc_auc_score(np.r_[np.zeros(len(nn[0])),np.ones(len(nn[1]))],np.r_[nn[0],nn[1]]));q['training_report']['strict_rejection']={'calibration':{'proxy_folds':4,'proxy_unknown_count':int((prox[:,6]>0).sum()),'proxy_unknown_false_accept':chosen[3],'validation_coverage':chosen[1],'validation_accuracy_when_accepted':chosen[2],'threshold_target_met':bool(chosen[0]),'known_max_novelty':chosen[4],'min_probability':chosen[5]},'regression_test':res,'note':'Thresholds chosen from class-held-out proxy validation only; test reused for reporting, not a fresh independent evaluation.'};joblib.dump(q,OUT/'strict_cached_heads_candidate.joblib',compress=3);(OUT/'strict_training_report.json').write_text(json.dumps(q['training_report'],indent=2));print(json.dumps(q['training_report']['strict_rejection'],indent=2),flush=True)
