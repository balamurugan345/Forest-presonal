"""Place this script in the project root. Default is non-destructive preparation."""
from pathlib import Path
from datetime import datetime
import argparse, json, shutil, warnings
import joblib, numpy as np, pandas as pd, sklearn
ROOT=Path(__file__).resolve().parent
p=argparse.ArgumentParser();p.add_argument('--heads',type=Path,default=ROOT/'cached_heads_candidate.joblib');p.add_argument('--activate',action='store_true',help='Replace active candidate only after backup; does not alter v2');a=p.parse_args()
trained=ROOT/'outputs/trained'; base=trained/'models_mlp128_candidate.joblib'; base=base if base.exists() else trained/'models_v2.joblib'; assert base.exists(),f'Original bundle absent: {base}'
heads=joblib.load(a.heads); old=joblib.load(base)
assert set(heads['species_clf'].classes_)==set(heads['image_rec'].classes_)
assert heads['category_clf'].n_features_in_==heads['species_clf'].n_features_in_==512
assert heads['category_clf'].hidden_layer_sizes==(128,)
print('Runtime scikit-learn:',sklearn.__version__,'trained:',heads['training_report']['sklearn_version'])
if sklearn.__version__!=heads['training_report']['sklearn_version']:
 print('Version differs. Candidate smoke tests will run, but reproducible retraining in this environment is recommended before activation.')
cache=trained/'embeddings_cache_v3.npz'; assert cache.exists(),'Copy the original v3 embedding cache to outputs/trained/ for validation'
with np.load(cache,allow_pickle=False) as z:
 assert str(z['fingerprint'])==heads['cache_fingerprint']; sample=z['X_base'][:20]
for clf in [heads['category_clf'],heads['species_clf']]:
 prob=clf.predict_proba(sample);assert np.isfinite(prob).all() and np.allclose(prob.sum(1),1,atol=1e-5)
assert len(heads['image_rec'].predict(sample))==len(sample)
bundle=dict(old)
for k in ['category_clf','category_temp','category_min_conf','species_clf','species_temp','image_rec']:bundle[k]=heads[k]
bundle.update(species_meta=pd.DataFrame(heads['species_meta_records']),model_version='v2.2-cached-heads-candidate',training_report={**old.get('training_report',{}),'cached_retraining':heads['training_report']})
# Preserve audio detector, encoders and existing unknown bank.
for k in ('audio_rec','enc_a','enc_v','stage1_detector','bgm','noise_type','cfg','unknown_bank'): assert bundle[k] is old[k]
out=trained/'models_retrained_candidate.joblib';joblib.dump(bundle,out,compress=3); reloaded=joblib.load(out); assert np.allclose(reloaded['category_clf'].predict_proba(sample),bundle['category_clf'].predict_proba(sample));print('Candidate prepared:',out)
if a.activate:
 stamp=datetime.now().strftime('%Y%m%d-%H%M%S');active=trained/'models_mlp128_candidate.joblib';meta=trained/'active_model.json'
 for f in [active,meta]:
  if f.exists(): shutil.copy2(f,f.with_name(f.name+'.backup-'+stamp))
 shutil.copy2(out,active)
 meta.write_text(json.dumps({'active_bundle':active.name,'fallback_bundle':'models_v2.joblib','rollback_env_override':'FD_MODEL_BUNDLE=v2'},indent=2));print('Activated candidate; backups created. Restart Streamlit.')
else:print('No production model changed. Review metrics and run full image tests before --activate.')
