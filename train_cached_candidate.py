"""Train model heads from the aligned v3 BioCLIP cache. Never overwrite the production bundle."""
from pathlib import Path
import copy, json, time, os, warnings
import numpy as np, pandas as pd, joblib, sklearn
from scipy.special import softmax
from scipy.optimize import minimize_scalar
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, log_loss, roc_auc_score, confusion_matrix
from scripts.train_mlp128_fixed import compute_cache_fingerprint, train_mlp128_with_external_val, _expected_calibration_error
from forest_detective.recognizer import OpenSetRecognizer
from forest_detective.config import OpenSetConfig
from forest_detective.taxonomy import CAT_NON_BIO
from forest_detective import VERDICT_KNOWN, VERDICT_NOISE
ROOT=Path(__file__).resolve().parent
OUT=Path(os.environ.get('FD_CANDIDATE_OUT',ROOT/'candidate_output'));OUT.mkdir(parents=True,exist_ok=True)
SEED=42
m=pd.read_csv(ROOT/'outputs/mlp128_training/split_manifest.csv'); z=np.load(ROOT/'outputs/trained/embeddings_cache_v3.npz',allow_pickle=False)
assert compute_cache_fingerprint(m,SEED)==str(z['fingerprint']), 'Cache fingerprint mismatch: refuse to train'
assert z['done_mask'].all() and bool(z['aug_done']); X=z['X_base']; A=z['X_tr_aug']; ai=z['aug_src']; assert np.isfinite(X).all() and np.isfinite(A).all(); assert (m.iloc[ai].split=='train').all(); assert not m.sha256_verified.duplicated().any()
sp=m.species_id.to_numpy(str); cat=m.biological_category.to_numpy(str); spl=m.split.to_numpy(str); group=m.group_id.to_numpy(str)
te=np.where(spl=='test')[0]; un=np.where(spl=='test_unseen')[0]; forbidden=set(group[np.r_[te,un]])
tr=np.where((spl=='train')&~np.isin(group,list(forbidden)))[0]; va=np.where((spl=='val')&~np.isin(group,list(forbidden)))[0]
assert not set(group[tr])&set(group[va]); assert not set(sp[un])&set(sp[tr]); assert set(cat[va])<=set(cat[tr]); assert set(sp[va])<=set(sp[tr]); assert set(sp[te])<=set(sp[tr]); assert not m.groupby('dhash_verified').split.nunique().gt(1).any()
amask=np.isin(ai,tr); Xa=np.vstack([X[tr],A[amask]]); ca=np.r_[cat[tr],cat[ai[amask]]]; sa=np.r_[sp[tr],sp[ai[amask]]]
print('clean split',len(tr),len(va),len(te),len(un),'augmented',int(amask.sum()),flush=True)
def probs(clf,x,t=1.): return softmax(np.log(np.clip(clf.predict_proba(x),1e-12,1))/t,axis=1)
def temperature(clf,x,y):
 return float(minimize_scalar(lambda t:log_loss(y,probs(clf,x,t),labels=clf.classes_),bounds=(.25,5),method='bounded').x)
def metrics(clf,x,y,t=1.):
 p=probs(clf,x,t); pred=clf.classes_[p.argmax(1)]; ok=pred==y
 return {'n':len(y),'accuracy':float(ok.mean()),'macro_f1':float(f1_score(y,pred,average='macro',zero_division=0)),'ece':_expected_calibration_error(ok,p.max(1))[0]}
classes=np.unique(ca); runs=[]; best=None
for lr,alpha,bs in [(1e-3,.001,64),(5e-4,.01,64),(1e-3,.01,128)]:
 r=train_mlp128_with_external_val(Xa,ca,X[va],cat[va],classes,alpha,lr,bs,max_epochs=110,patience=16,seed=SEED)
 runs.append(dict(lr=lr,alpha=alpha,batch_size=bs,val_f1=r['best_val_f1'],epoch=r['best_epoch'])); print('MLP',runs[-1],flush=True)
 if best is None or r['best_val_f1']>best['best_val_f1']:best=r
cc=best['model']; ct=temperature(cc,X[va],cat[va]); cp=probs(cc,X[va],ct); correct=cc.classes_[cp.argmax(1)]==cat[va]; cat_thr=.5
for th in np.linspace(.4,.9,26):
 mask=cp.max(1)>=th
 if mask.mean()>=.60 and correct[mask].mean()>=.95: cat_thr=float(th);break
# All real train labels except background; species classifier trained separately from category head.
bio_a=ca!=CAT_NON_BIO; bio_va=va[cat[va]!=CAT_NON_BIO]; bio_te=te[cat[te]!=CAT_NON_BIO]; bio_tr=tr[cat[tr]!=CAT_NON_BIO]; neg_tr=tr[cat[tr]==CAT_NON_BIO]
sp_trials=[]; bestsp=None; best_f=-1
for C in (.5,1.,2.,5.,10.):
 clf=LogisticRegression(C=C,class_weight='balanced',max_iter=1500,random_state=SEED).fit(Xa[bio_a],sa[bio_a]); f=f1_score(sp[bio_va],clf.predict(X[bio_va]),average='macro',zero_division=0);sp_trials.append({'C':C,'val_macro_f1':float(f)});print('species',sp_trials[-1],flush=True)
 if f>best_f: bestsp=clf;best_f=f
sc=bestsp; st=temperature(sc,X[bio_va],sp[bio_va]); assert set(sc.classes_)==set(sp[bio_tr]);
# Base-only open-set fit avoids near-identical augmentation views in radius-calibration folds.
rec=OpenSetRecognizer(OpenSetConfig(),modality='image',C=.5,pca_dims=64,use_cosine_hybrid=True,noise_max_bio_prob=.45,image_noise_max_bio_prob=.45).fit(X[bio_tr],sp[bio_tr],X[neg_tr],seed=SEED)
# The runtime replaces rec.top and rec.probs with unscaled species head values; reproduce that during calibration.
meta=m[['species_id','common_name','scientific_name','biological_category']].drop_duplicates('species_id'); cat_map=dict(zip(meta.species_id,meta.biological_category))
def evidence(rec,cc,ct,sc,st,idx):
 pp=rec.predict(X[idx]); pc=probs(cc,X[idx],ct); ps=probs(sc,X[idx],st)
 for i,p in enumerate(pp):
  p.category_probs=dict(zip(cc.classes_,map(float,pc[i])));p.bio_category=str(cc.classes_[pc[i].argmax()]);p.category_confidence=float(pc[i].max());p.probs=dict(zip(sc.classes_,map(float,ps[i])));p.top=str(sc.classes_[ps[i].argmax()]);p.top_prob=float(ps[i].max())
 return pp
v=evidence(rec,cc,ct,sc,st,bio_va); novel=np.array([p.novelty for p in v]);dist=np.array([p.distances[p.top] for p in v]); pmax=np.array([p.top_prob for p in v]); margin=np.array([p.top_prob-sorted(p.probs.values())[-2] for p in v]); ok=np.array([p.top==s for p,s in zip(v,sp[bio_va])]); agree=np.array([p.bio_category==cat_map[p.top] and p.category_confidence>=cat_thr and p.bio_prob>=.45 for p in v])
opts=[]
for nq in np.quantile(np.maximum(novel,dist),[.55,.65,.75,.85,.9,.95,.98]):
 for prob in [.45,.55,.65,.7,.75,.8,.85,.9]:
  hit=agree&(novel<=nq)&(dist<=nq)&(pmax>=prob)&(margin>=.08); cov=hit.mean(); precision=ok[hit].mean() if hit.any() else 0.
  opts.append((precision>=.95 and cov>=.40,float(cov),float(precision),float(nq),prob))
passopts=[x for x in opts if x[0]]; chosen=max(passopts,key=lambda x:(x[1],x[2])) if passopts else max(opts,key=lambda x:(x[2] if x[1]>=.2 else 0.,x[1]))
rec.cfg.known_max_novelty=chosen[3];rec.cfg.known_min_prob=chosen[4];rec.cfg.new_min_novelty=max(chosen[3]+.05,float(np.quantile(novel,.95)));rec.cfg.image_new_min_novelty=rec.cfg.new_min_novelty
print('open-set calibrated',chosen,rec.cfg,flush=True)
def openset_eval(rec,cc,ct,sc,st,thr):
 out={}; preds={}
 for name,idx in [('known',bio_te),('unseen',un),('negative',te[cat[te]==CAT_NON_BIO])]:
  pp=evidence(rec,cc,ct,sc,st,idx); nov=[p.novelty for p in pp]; pp=[rec.decide(p,quality=1.,species_categories=cat_map,category_min_conf=thr) for p in pp]; accepted=np.array([p.verdict==VERDICT_KNOWN for p in pp]); good=np.array([p.top==s for p,s in zip(pp,sp[idx])]);out[name]={'n':len(idx),'confirmed_rate':float(accepted.mean()),'confirmed_correct_rate':float(good[accepted].mean()) if accepted.any() else None,'noise_rate':float(np.mean([p.verdict==VERDICT_NOISE for p in pp]))};preds[name]=nov
 out['novelty_auroc']=float(roc_auc_score(np.r_[np.zeros(len(bio_te)),np.ones(len(un))],np.r_[preds['known'],preds['unseen']]))
 return out
report={'sklearn_version':sklearn.__version__,'cache_fingerprint':str(z['fingerprint']),'counts':{'train':len(tr),'val':len(va),'test':len(te),'unseen':len(un),'train_aug':int(amask.sum()),'excluded_train':int((spl=='train').sum()-len(tr)),'excluded_val':int((spl=='val').sum()-len(va))},'category_trials':runs,'species_trials':sp_trials,'category_temperature':ct,'category_min_conf':cat_thr,'species_temperature':st,'category_test':metrics(cc,X[te],cat[te],ct),'species_test':metrics(sc,X[bio_te],sp[bio_te],st),'species_class_count':len(sc.classes_),'open_set_validation_selection':{'precision_target_met':bool(chosen[0]),'coverage':chosen[1],'accuracy_when_accepted':chosen[2],'novelty_threshold':chosen[3],'min_probability':chosen[4]},'open_set_test':openset_eval(rec,cc,ct,sc,st,cat_thr)}
# Baseline comparison is best-effort due to original pandas/sklearn serialization versions.
try:
 warnings.filterwarnings('ignore'); orig=pd.StringDtype.__init__
 if int(pd.__version__.split('.')[0])<3:
  pd.StringDtype.__init__=lambda self,storage=None,na_value=None:orig(self,storage)
 try: baseline=joblib.load(next(p for p in [ROOT/'outputs/trained/models_mlp128_candidate.joblib',ROOT/'models/models_mlp128_candidate.joblib',ROOT/'outputs/trained/models_v2.joblib'] if p.exists()))
 finally: pd.StringDtype.__init__=orig
 bc=baseline['category_clf'];bs=baseline['species_clf'];common=bio_te[np.isin(sp[bio_te],bs.classes_)]; report['baseline_comparison']={'category':metrics(bc,X[te],cat[te],baseline.get('category_temp',1.)),'species_all_test':metrics(bs,X[bio_te],sp[bio_te],baseline.get('species_temp',1.)),'species_common_baseline':metrics(bs,X[common],sp[common],baseline.get('species_temp',1.)),'species_common_candidate':metrics(sc,X[common],sp[common],st),'note':'Baseline loaded with pandas compatibility shim; sklearn original 1.9 vs runtime 1.8. Existing baseline may have been trained on overlapping groups.'}
except Exception as e:report['baseline_comparison_error']=repr(e)
meta=meta.assign(in_reference_library=meta.species_id.isin(sc.classes_))
patch={'category_clf':cc,'category_temp':ct,'category_min_conf':cat_thr,'species_clf':sc,'species_temp':st,'image_rec':rec,'species_meta_records':meta.to_dict('records'),'cache_fingerprint':str(z['fingerprint']),'training_report':report}
joblib.dump(patch,OUT/'cached_heads_candidate.joblib',compress=3); (OUT/'training_report.json').write_text(json.dumps(report,indent=2)); print(json.dumps(report,indent=2),flush=True)
