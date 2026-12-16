"""Phase 2 independent performance replication, integration checks and handoff.
Run from the repository root using the validation venv. Never saves a fitted model.
"""
from pathlib import Path
import argparse, hashlib, json, os, platform, sys, time, threading, subprocess, zipfile
from datetime import datetime, timezone
from importlib import metadata

# Constrain the available process pool for reproducibility and laptop safety.
# The original estimators and grid retain n_jobs=-1; effective worker limit is recorded.
os.environ['LOKY_MAX_CPU_COUNT'] = '4'
for var in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[var] = '1'
import numpy as np
import pandas as pd
import joblib, psutil, sklearn
from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parents[1]
D=ROOT/'dashboard_data'; O=ROOT/'outputs/ml_validation'; EV=ROOT/'evidence/ml_validation'; H=ROOT/'handoff'
HASH='947125945138b810add3f649de96d560e8b606e2c2e5df275d377686ada4ab7d'
NAMES=['Logistic Regression','Random Forest','Extra Trees','Tuned Logistic Regression']
HIST={'Logistic Regression':(0.6994,0.6593),'Random Forest':(0.7254,0.6202),'Extra Trees':(0.7062,0.6005),'Tuned Logistic Regression':(0.7073,0.6678)}
FAIR_COLS=['Gender','Samples','Actual Dropout Rate','Predicted Dropout Rate','Dropout Recall (TPR)','False Positive Rate (FPR)']

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def readj(p): return json.loads(Path(p).read_text(encoding='utf-8'))
def writej(p,obj): Path(p).write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def log(s):
    print(s,flush=True)
    with (EV/'final_execution_log.txt').open('a',encoding='utf-8') as f: f.write(str(s)+'\n')
def verify_protected():
    original=readj(O/'protected_checksums.json')['before']
    now={name:sha(ROOT/name) for name in original}
    assert original==now,'A protected file changed since core run. Stop and inspect; do not restore automatically.'
    assert sha(D/'dropout_model.pkl')==HASH
    return now

def setup():
    assert Path.cwd().resolve()==ROOT,'Run from repository root'
    assert sklearn.__version__=='1.6.1'
    assert readj(EV/'core_validation_results.json')['status']=='PASS'
    for p in (O,EV,H): p.mkdir(parents=True,exist_ok=True)
    verify_protected()
    model=joblib.load(D/'dropout_model.pkl')
    df=pd.read_csv(ROOT/'data.csv',sep=';'); df.columns=df.columns.str.replace('\ufeff','',regex=False).str.strip()
    features=list(model.feature_names_in_); classes=list(model.classes_)
    X=df[features]; y=df.Target
    xt,xv,yt,yv=train_test_split(X,y,test_size=.2,random_state=42,stratify=y)
    assert (len(xt),len(xv))==(3539,885)
    held=pd.read_csv(D/'test_students.csv')
    np.testing.assert_array_equal(held.Original_Row_Index,xv.index)
    np.testing.assert_array_equal(held.Target,yv)
    np.testing.assert_allclose(held[features],xv)
    return model,df,xt,xv,yt,yv,features,classes

def measure(fn):
    """Wall time and sampled process-tree RSS; sums may double count shared pages."""
    process=psutil.Process(); stop=threading.Event(); peak=0; samples=0
    def sample():
        nonlocal peak,samples
        total=0
        try: procs=[process]+process.children(recursive=True)
        except psutil.Error: procs=[process]
        for p in procs:
            try: total+=p.memory_info().rss
            except psutil.Error: pass
        peak=max(peak,total); samples+=1
    sample(); baseline=peak
    def loop():
        while not stop.wait(.02): sample()
    t=threading.Thread(target=loop,daemon=True); t.start(); start=time.perf_counter()
    try: result=fn()
    finally:
        seconds=time.perf_counter()-start; stop.set(); t.join(); sample()
    return result,seconds,peak/2**20,baseline/2**20,samples

def benchmark(ctx):
    model,df,xt,xv,yt,yv,features,classes=ctx
    prep=model.named_steps['preprocessor']
    models={NAMES[0]:LogisticRegression(max_iter=2000,class_weight='balanced',random_state=42),
            NAMES[1]:RandomForestClassifier(n_estimators=300,class_weight='balanced',random_state=42,n_jobs=-1),
            NAMES[2]:ExtraTreesClassifier(n_estimators=300,class_weight='balanced',random_state=42,n_jobs=-1),
            NAMES[3]:clone(model.named_steps['classifier'])}
    rows=[]; measured={}; provenance={}; comparison=pd.read_csv(D/'model_comparison.csv')
    assert list(comparison.columns)==['Model','Accuracy','Macro F1'] and comparison.Model.tolist()==NAMES
    def record(name,operation,result,acc=None,f1=None):
        _,secs,peak,base,n=result
        rows.append(dict(model=name,operation=operation,wall_seconds=secs,peak_process_tree_rss_mib=peak,
                         starting_process_tree_rss_mib=base,rss_samples=n,accuracy=acc,macro_f1=f1))
        log(f'{name} | {operation}: {secs:.6f} s, peak process-tree RSS {peak:.2f} MiB ({n} samples)')
    env={'python':sys.version,'platform':platform.platform(),'processor':platform.processor(),
         'logical_cpu_count':os.cpu_count(),'physical_cpu_count':psutil.cpu_count(logical=False),
         'joblib_effective_n_jobs_minus_one':joblib.effective_n_jobs(-1),'loky_max_cpu_count':os.environ['LOKY_MAX_CPU_COUNT'],
         'total_ram_mib':psutil.virtual_memory().total/2**20,'available_ram_mib_at_start':psutil.virtual_memory().available/2**20,
         'native_thread_limit':1,'execution_utc':datetime.now(timezone.utc).isoformat(),
         'packages':{p:metadata.version(p) for p in ['numpy','pandas','scipy','scikit-learn','joblib','threadpoolctl','psutil','shap','streamlit','plotly','matplotlib','nbformat','nbconvert','ipykernel']},
         'timing_method':'perf_counter; one measured run per operation; pipeline fit includes preprocessing; prediction includes preprocessing; grid includes 50 CV fits and refit',
         'memory_method':'20 ms sampled sum of parent and recursive children RSS; MiB; includes existing process/worker memory and may double count shared pages or miss short peaks; not isolated allocation',
         'parallelism_note':'Original n_jobs=-1 retained; loky pool capped at four via LOKY_MAX_CPU_COUNT, native BLAS/OpenMP limited to one thread. Forest threading may use all available logical CPUs.'}
    writej(O/'performance_environment.json',env)
    with threadpool_limits(limits=1):
        for name,est in models.items():
            log('Fitting independent clone: '+name)
            pipe=Pipeline([('preprocessor',clone(prep)),('classifier',est)])
            fit=measure(lambda:pipe.fit(xt,yt)); record(name,'pipeline_fit',fit)
            pr=measure(lambda:pipe.predict(xv)); pred=pr[0]
            acc=float(accuracy_score(yv,pred)); f1=float(f1_score(yv,pred,average='macro'))
            record(name,'heldout_predict',pr,acc,f1)
            measured[name]={'accuracy':acc,'macro_f1':f1,'matches_historical_rounding':bool(np.allclose([acc,f1],HIST[name],rtol=0,atol=.000051))}
            del pipe,fit,pr
        canonical=measure(lambda:model.predict(xv)); pred=canonical[0]
        record(NAMES[3],'canonical_heldout_predict',canonical,float(accuracy_score(yv,pred)),float(f1_score(yv,pred,average='macro')))
        proba=measure(lambda:model.predict_proba(xv)); record(NAMES[3],'canonical_heldout_predict_proba',proba)
        grid=GridSearchCV(Pipeline([('preprocessor',clone(prep)),('classifier',LogisticRegression(max_iter=3000,random_state=42))]),
                          {'classifier__C':[.01,.1,1,10,100],'classifier__class_weight':['balanced',None],'classifier__solver':['lbfgs']},
                          scoring='f1_macro',cv=StratifiedKFold(n_splits=5,shuffle=True,random_state=42),n_jobs=-1,verbose=1)
        log('Reproducing GridSearchCV: 10 configurations x 5 folds + final refit')
        with joblib.parallel_config(backend='loky',inner_max_num_threads=1):
            search=measure(lambda:grid.fit(xt,yt))
        record(NAMES[3],'gridsearch_cv_including_refit',search)
        grid_pred=grid.predict(xv)
        grid_info={'best_params':grid.best_params_,'best_cv_macro_f1':float(grid.best_score_),
                   'historical_cv_macro_f1':.6839,'matches_historical_cv_rounding':bool(abs(grid.best_score_-.6839)<=.000051),
                   'matches_historical_best_params':grid.best_params_=={'classifier__C':.1,'classifier__class_weight':'balanced','classifier__solver':'lbfgs'},
                   'candidate_count':len(grid.cv_results_['params']),'folds':grid.n_splits_,
                   'cv_fits':len(grid.cv_results_['params'])*grid.n_splits_,
                   'heldout_accuracy':float(accuracy_score(yv,grid_pred)), 'heldout_macro_f1':float(f1_score(yv,grid_pred,average='macro')),
                   'heldout_predictions_identical_to_canonical':bool(np.array_equal(grid_pred,pred))}
        pd.DataFrame(grid.cv_results_)[['param_classifier__C','param_classifier__class_weight','param_classifier__solver','mean_test_score','std_test_score','rank_test_score','mean_fit_time','std_fit_time']].to_csv(O/'gridsearch_cv_results.csv',index=False)
    pd.DataFrame(rows).to_csv(O/'model_runtime.csv',index=False)
    writej(O/'performance_results.json',{'replicated_estimators':measured,'gridsearch':grid_info})
    for name in NAMES:
        mask=comparison.Model.eq(name)
        if name==NAMES[3]:
            comparison.loc[mask,['Accuracy','Macro F1']]=[accuracy_score(yv,pred),f1_score(yv,pred,average='macro')]
            provenance[name]={'source':'preserved canonical model; held-out predictions','clone_replication':measured[name]}
        elif measured[name]['matches_historical_rounding']:
            comparison.loc[mask,['Accuracy','Macro F1']]=[measured[name]['accuracy'],measured[name]['macro_f1']]
            provenance[name]={'source':'independently refitted original configuration; matches historical rounding','replication':measured[name]}
        else:
            provenance[name]={'source':'historical original notebook; replicated metrics differed, retained historical values','replication':measured[name]}
            log('REVIEW: baseline replication differs from historical rounding: '+name)
    metrics=readj(D/'final_metrics.json')
    if grid_info['matches_historical_cv_rounding'] and grid_info['matches_historical_best_params']:
        metrics['cv_macro_f1']=grid_info['best_cv_macro_f1']; metrics['cv_score_source']='Independently rerun original GridSearchCV; historical rounded result reproduced. Canonical model preserved.'
    else:
        log('REVIEW: grid replication differs; canonical model and historical CV score retained.')
    comparison.to_csv(D/'model_comparison.csv',index=False); writej(O/'model_comparison_provenance.json',provenance); writej(D/'final_metrics.json',metrics)
    verify_protected(); log('Performance experiments finished; original model and protected files unchanged.')

def integration(ctx):
    model,df,xt,xv,yt,yv,features,classes=ctx
    from streamlit.testing.v1 import AppTest
    from explainability import explain_dropout
    checks={}
    def check(name,condition):
        assert condition,name
        checks[name]='PASS'; log('PASS: '+name)
    held=pd.read_csv(D/'test_students.csv'); pred=model.predict(held[features]); probs=model.predict_proba(held[features]); y=held.Target
    check('held-out exact schema and size',held.columns.tolist()==['Original_Row_Index',*features,'Target'] and len(held)==885 and held.Original_Row_Index.is_unique)
    check('prediction and probability shape / sums',pred.shape==(885,) and probs.shape==(885,3) and np.allclose(probs.sum(axis=1),1) and np.all((probs>=0)&(probs<=1)))
    m=readj(D/'final_metrics.json'); schema=readj(D/'model_schema.json')
    check('model schema and ordering',schema['feature_names']==features and schema['target_classes']==classes and schema['model_sha256']==HASH)
    check('canonical metrics match exports',np.allclose([accuracy_score(y,pred),f1_score(y,pred,average='macro')],[m['accuracy'],m['macro_f1']],atol=1e-12,rtol=0))
    comp=pd.read_csv(D/'model_comparison.csv'); check('model comparison contract',comp.columns.tolist()==['Model','Accuracy','Macro F1'] and comp.Model.tolist()==NAMES and comp[['Accuracy','Macro F1']].apply(lambda s:s.between(0,1).all()).all() and np.allclose(comp.iloc[-1][['Accuracy','Macro F1']].astype(float),[m['accuracy'],m['macro_f1']]))
    cr=pd.read_csv(D/'classification_report.csv'); expected=classification_report(y,pred,labels=classes,output_dict=True,zero_division=0)
    check('classification report matches predictions',cr.columns.tolist()==['Class','Precision','Recall','F1-score','Support'] and cr.Class.tolist()==classes and np.allclose(cr.iloc[:,1:].to_numpy(float),[[expected[c][k] for k in ['precision','recall','f1-score','support']] for c in classes]))
    cm=pd.read_csv(D/'confusion_matrix.csv'); check('multiclass confusion matrix',cm.columns.tolist()==['Actual',*['Predicted '+c for c in classes]] and cm.Actual.tolist()==classes and np.array_equal(cm.iloc[:,1:].to_numpy(),confusion_matrix(y,pred,labels=classes)))
    fair=pd.read_csv(D/'fairness_results.csv'); fsum=readj(D/'fairness_summary.json'); actual=np.array(y=='Dropout'); pos=pred=='Dropout'; rows=[]
    for g in fair.Gender:
        mask=held.Gender.to_numpy()==g; tn,fp,fn,tp=confusion_matrix(actual[mask],pos[mask],labels=[False,True]).ravel(); n=mask.sum(); rows.append([g,n,(tp+fn)/n,(tp+fp)/n,tp/(tp+fn),fp/(fp+tn)])
    check('fairness schema and all group rates',fair.columns.tolist()==FAIR_COLS and np.allclose(fair.to_numpy(float),rows))
    gaps=[fair[c].max()-fair[c].min() for c in FAIR_COLS[3:]]
    check('fairness summary matches group rates',np.allclose([*gaps,max(gaps[1:])],[fsum['demographic_parity_difference'],fsum['tpr_difference'],fsum['fpr_difference'],fsum['equalized_odds_difference']]) and fsum['evaluation_sample_count']==885)
    s=pd.read_csv(D/'shap_importance.csv'); check('SHAP table schema and transformed feature coverage',s.columns.tolist()==['Feature','Mean_SHAP'] and len(s)==238 and set(s.Feature)==set(model.named_steps['preprocessor'].get_feature_names_out()) and np.isfinite(s.Mean_SHAP).all() and (s.Mean_SHAP>=0).all())
    ex=explain_dropout(model,xt,xv.iloc[[0]])
    check('optional individual SHAP helper additivity',abs(ex['reconstructed_score']-ex['decision_score'])<1e-7)
    writej(O/'individual_explanation_example.json',ex)
    pages={'Dataset Overview':'Dataset Overview','Exploratory Data Analysis':'Exploratory Data Analysis','Model Performance':'Model Performance Comparison','Student Prediction':'Student Dropout Prediction','Explainable AI (SHAP)':'Explainable AI - SHAP','Fairness Analysis':'Fairness Analysis by Gender'}
    for page,header in pages.items():
        at=AppTest.from_file(str(ROOT/'app.py'),default_timeout=90).run()
        assert not at.exception, str(at.exception)
        at.sidebar.radio[0].set_value(page).run()
        check('Streamlit page: '+page,not at.exception and header in [h.value for h in at.header])
        if page=='Student Prediction':
            at.button[0].click().run()
            check('Streamlit existing-student prediction',not at.exception and 'Prediction Result' in [h.value for h in at.subheader])
            # Existing student is currently full-dataset by design; handoff explains integration.
            radios=[r for r in at.radio if r.label=='Choose Prediction Mode']
            assert len(radios)==1
            radios[0].set_value('New Student').run()
            buttons=[b for b in at.button if b.label=='Predict New Student']
            assert len(buttons)==1
            buttons[0].click().run()
            check('Streamlit new-student default prediction',not at.exception and 'Prediction Result' in [h.value for h in at.subheader])
    protected=verify_protected(); check('all protected file checksums unchanged',sha(D/'dropout_model.pkl')==HASH)
    writej(EV/'final_integration_results.json',{'status':'PASS','checks':checks,'streamlit_version':metadata.version('streamlit'),'plotly_version':metadata.version('plotly'),'scope':'AppTest execution of current unmodified app; not browser visual QA or testing Malak future integration','model_sha256':HASH})

# Exact allowlist prevents a replacement app, dataset, model, report or unrelated files in the handoff.
FILES=['Model_Explainability_Validation.ipynb',*[f'validation/{n}' for n in ['CORE_README.md','requirements-validation.txt','requirements-ui.txt','finalize_youssef.py','explainability.py','FINAL_README.md']],
       *[f'dashboard_data/{n}' for n in ['model_schema.json','final_metrics.json','classification_report.csv','confusion_matrix.csv','test_students.csv','model_comparison.csv','shap_importance.csv','fairness_results.csv','fairness_summary.json']],
       *[f'outputs/explainability/{n}.png' for n in ['shap_global_importance','shap_beeswarm','shap_waterfall']], 'outputs/fairness/group_confusion_matrices.csv','outputs/fairness/fairness_comparison.png',
       *[f'outputs/ml_validation/{n}' for n in ['environment.json','shap_validation.json','model_comparison_provenance.json','protected_checksums.json','performance_environment.json','performance_results.json','gridsearch_cv_results.csv','model_runtime.csv','individual_explanation_example.json','package_versions.txt']],
       *[f'evidence/ml_validation/{n}' for n in ['core_validation_results.json','final_integration_results.json','final_execution_log.txt']], 'handoff/Youssef_Handoff.md']

def table(frame):
    def fmt(x):
        if pd.isna(x): return 'N/A'
        if isinstance(x,(float,np.floating)): return f'{x:.6f}'
        return str(x).replace('|','\\|')
    return '| '+' | '.join(map(str,frame.columns))+' |\n| '+' | '.join(['---']*len(frame.columns))+' |\n'+'\n'.join('| '+' | '.join(fmt(x) for x in row)+' |' for row in frame.itertuples(index=False,name=None))

def handoff():
    m=readj(D/'final_metrics.json'); fair=readj(D/'fairness_summary.json'); shp=readj(O/'shap_validation.json'); perf=readj(O/'performance_results.json'); env=readj(O/'performance_environment.json'); integ=readj(EV/'final_integration_results.json'); prov=readj(O/'model_comparison_provenance.json'); runtime=pd.read_csv(O/'model_runtime.csv'); cr=pd.read_csv(D/'classification_report.csv'); cm=pd.read_csv(D/'confusion_matrix.csv'); fc=pd.read_csv(D/'fairness_results.csv'); gc=pd.read_csv(ROOT/'outputs/fairness/group_confusion_matrices.csv'); comp=pd.read_csv(D/'model_comparison.csv'); g=perf['gridsearch']; schema=readj(D/'model_schema.json')
    review=[]
    for name,r in perf['replicated_estimators'].items():
        if not r['matches_historical_rounding']: review.append(f'- {name}: fresh refit differs from historical rounding. See performance_results.json; canonical model was not changed.')
    if not(g['matches_historical_cv_rounding'] and g['matches_historical_best_params']): review.append('- GridSearchCV result differs from historical rounding or best parameters; both results are documented, historical CV retained in canonical metrics.')
    if not g['heldout_predictions_identical_to_canonical']: review.append('- Fresh grid-search held-out predictions differ from the preserved canonical model; no replacement made.')
    if not review: review=['- No historical metric or grid parameter discrepancies detected at the configured rounding tolerance.']
    text=f'''# Youssef Khaled (247637) — Phase 2 handoff

MSA University | Dr. Rabab Nabawy | Explainable & Fair Student Dropout Prediction

## Contribution and preservation
Independent validation of Ahmed's original fitted tuned Logistic Regression pipeline; exact held-out split reconstruction; dashboard-ready metrics, schema and test examples; SHAP and gender-group fairness reproduction; separate performance replication and application contract/UI smoke tests. No canonical model was retrained or replaced; independent clones were fit for measurement only. Malak owns dashboard/report/presentation integration and Mostafa owns computational Spark benchmarking.

Original SHA-256 before and after: `{HASH}`. See `outputs/ml_validation/protected_checksums.json` and final integration results. Original data, notebook, application, requirements, full dataset export, report and slides remain unchanged.

## Model and data
4,424 records; 36 original predictors; 30 retained ({len(schema['categorical_features'])} categorical and {len(schema['numerical_features'])} numerical). Six second-semester variables are excluded, as is the EDA-only Age Group. Original stratified 80/20 split with seed 42 (3,539 training; 885 test). Median imputation + StandardScaler for numerical data; most-frequent imputation + OneHotEncoder(handle_unknown="ignore") for categorical data. Tuned Logistic Regression uses C=0.1, balanced class weights, lbfgs and max_iter=3000. This is a first-semester-informed prediction horizon, subject to availability of each retained feature, not an admission-time prediction.

## Report-ready evaluation
On the reconstructed held-out subset, the preserved classifier achieved accuracy {m['accuracy']:.4%}, macro precision {m['macro_precision']:.4%}, macro recall {m['macro_recall']:.4%}, macro F1 {m['macro_f1']:.4%} and weighted F1 {m['weighted_f1']:.4%}. Macro F1 weights all outcome classes equally and is appropriate for the imbalanced target. The tuned classifier had higher historical macro F1 than the random forest despite the latter's higher accuracy. Enrolled has the weakest F1 in the saved evaluation; its intermediate outcome may overlap with the other classes, but this is an interpretation rather than a demonstrated cause. Dropout recall {float(cr.loc[cr.Class.eq('Dropout'),'Recall'].iloc[0]):.2%} means the classifier detects that fraction of actual dropout cases, not that its individual probabilities are calibrated.

{table(comp)}

Model comparison provenance (per row):
'''+'\n'.join(f'- {k}: {v["source"]}' for k,v in prov.items())+f'''

Classification report:

{table(cr)}

Confusion matrix (rows actual, columns predicted):

{table(cm)}

## SHAP methodology and results
The fitted preprocessor produced {shp['transformed_features']} transformed inputs. LinearExplainer used the first {shp['background_rows']} transformed training rows as background and the first {shp['test_rows_explained']} held-out rows for explanations. The Dropout output was selected using the fitted class ordering. The maximum additivity error was {shp['max_additivity_error']:.3g}, validating reconstruction of the linear decision score. The highest mean absolute contribution was {shp['top_mean_abs_shap']:.6f} for `{shp['top_feature']}`. These values quantify model associations and score contributions, not direct probability changes or causal effects. The individual example is original row {shp['example_original_row_index']}, actual {shp['example_actual']}, predicted {shp['example_prediction']}; class probabilities: {json.dumps(shp['example_probabilities'])}. The waterfall explicitly explains Dropout even if the predicted class is different.

Figures: `outputs/explainability/shap_global_importance.png`, `shap_beeswarm.png`, `shap_waterfall.png`.

## Fairness methodology and results
Fairness was evaluated on the same 885 held-out cases, treating predicted Dropout as positive and Enrolled/Graduate as negative. TPR is TP/(TP+FN), FPR is FP/(FP+TN), demographic parity difference is max minus min predicted dropout rate, and equalized odds difference is the maximum of the TPR and FPR gaps. Group codes are retained as Gender 0 and Gender 1. The demographic parity difference was {fair['demographic_parity_difference']:.4f}, the TPR difference {fair['tpr_difference']:.4f}, the FPR difference {fair['fpr_difference']:.4f}, and equalized odds difference {fair['equalized_odds_difference']:.4f}. These gaps require investigation and do not alone establish discrimination or prove fairness. The project should be described as fairness-aware. Full-dataset group aggregation is separate from this held-out evaluation.

{table(fc)}

{table(gc)}

## Performance experiment (new measurements)
Fresh estimator clones, original preprocessing and exact training/testing split; original estimator and grid configurations maintained. One run per operation; this is a reproducibility/performance snapshot, not a robust estimate of timing variability. Pipeline fit and prediction include preprocessing; GridSearchCV includes 50 fits plus refitting. Runtime is wall-clock perf_counter. Sampled process-tree RSS includes Python and children, may double-count shared pages and miss brief peaks; values are total process memory, not isolated incremental allocations. This is an ML experiment, not Mostafa's Pandas-versus-Spark benchmark. Do not compare numbers across different hardware as if controlled.

Execution environment: `{env['platform']}`; {env['logical_cpu_count']} logical CPUs, joblib effective n_jobs(-1) {env['joblib_effective_n_jobs_minus_one']}; {env['total_ram_mib']:.0f} MiB RAM. Native thread limit 1; loky pool capped at four; forest threading may use all available logical CPUs. See `performance_environment.json` for exact versions and limits.

{table(runtime)}

GridSearchCV replicated best params: `{json.dumps(g['best_params'])}`. CV Macro F1 {g['best_cv_macro_f1']:.6f} (original rounded reference 0.6839). Candidate configurations {g['candidate_count']}, folds {g['folds']}, CV fits {g['cv_fits']}; fresh grid held-out predictions identical to canonical: {g['heldout_predictions_identical_to_canonical']}. Canonical metric CV source: {m['cv_score_source']}.

## Integration instructions for Malak
- `model_schema.json`: load the exact ordered feature list and classes; exclude Target and Original_Row_Index from predict inputs. No model replacement required.
- `final_metrics.json`: display accuracy, macro F1 and CV F1 dynamically, retaining `cv_score_source` as provenance. All score values are fractions.
- `classification_report.csv`: replace historical hardcoded classification table; format Precision, Recall and F1-score as percentages; Support is integer.
- `confusion_matrix.csv`: use Actual as row labels and Predicted ... as columns.
- `test_students.csv`: use this only for Existing Student prediction examples. Keep `students.csv` for full-dataset EDA and input options. Use held-out row position or Original_Row_Index for selection, pass only ordered `feature_names`, and show actual Target separately. Do not replace the full dataset.
- `model_comparison.csv`, `fairness_results.csv`, `shap_importance.csv`: preserve exact existing schemas. Fairness rates and model metrics are fractions. `fairness_summary.json` contains held-out group differences; `shap_importance.csv` refers to transformed features, not raw columns.
- Optional `validation/explainability.py`: `explain_dropout(model, X_train, one_row)` returns the explained class, positive/negative score contributions, base and reconstructed decision score. Training background must come from the original training split. It is not wired into app.py; integration is optional and belongs to Malak.

## Testing and reproducibility
Core notebook executed with saved outputs. Final integration checks: {len(integ['checks'])} passed. Streamlit AppTest exercised all six existing pages and both student prediction modes on the unmodified application; this is not browser visual testing or validation of future app changes. Current Existing Student mode still uses full-dataset rows until Malak integrates the new file. See `evidence/ml_validation/core_validation_results.json`, `final_integration_results.json`, `final_execution_log.txt`, and actual figures. Package versions are in `outputs/ml_validation/package_versions.txt`.

## Presentation-ready points
- 30 fitted features, 885 held-out predictions, preserved model checksum.
- Accuracy {m['accuracy']:.2%}; Macro F1 {m['macro_f1']:.2%}; weakest outcome Enrolled.
- SHAP verified for 300 held-out samples; top transformed feature: {shp['top_feature']}.
- Fairness gaps: demographic parity {fair['demographic_parity_difference']*100:.2f} percentage points; equalized odds {fair['equalized_odds_difference']*100:.2f} percentage points. Fairness evaluated, not guaranteed.
- Report actual ML runtime and separate Spark results from Mostafa; do not imply these are distributed ML measurements.

## Limitations and unresolved items
- Single-institution data limits external generalization; retrospective test-set comparisons may bias model selection if used to select the final model. No external validation, calibration or fairness mitigation claimed.
- Predictions are educational decision support, not automated authority over students. No causal claim from SHAP. Gender gaps must be interpreted with base rates and context.
- One run per operation; hardware-specific timing and approximate RSS. Browser screenshots, if needed, should be collected from the actual local application; no artificial screenshots provided.
- Malak must integrate the new artifacts, then test her updated dashboard and final report/presentation. Official rubric not separately verified in this workflow.
'''+'\n'.join(review)+'''\n
## Reproduce
Activate the Python 3.11 validation environment; install `validation/requirements-validation.txt` and `validation/requirements-ui.txt` with compatible dependencies. Execute `Model_Explainability_Validation.ipynb` with the registered kernel, then run `python validation/finalize_youssef.py` from project root. See `validation/FINAL_README.md`. The archive manifest identifies exact project-relative artifacts.\n'''
    (H/'Youssef_Handoff.md').write_text(text,encoding='utf-8')

def package():
    verify_protected(); assert readj(EV/'final_integration_results.json')['status']=='PASS'
    manifest=[]
    extras=[str(p.relative_to(ROOT)).replace('\\','/') for p in sorted(EV.glob('*.png')) if p.is_file()]
    for name in FILES+extras:
        p=ROOT/name; assert p.is_file(),f'Missing artifact: {name}'
        schema=None
        if p.suffix=='.csv': schema={'columns':pd.read_csv(p,nrows=0).columns.tolist()}
        elif p.suffix=='.json': schema={'top_level_keys':list(readj(p))}
        purpose=('dashboard integration artifact' if name.startswith('dashboard_data/') else 'reproducible implementation / instructions' if name.startswith('validation/') or p.suffix=='.ipynb' else 'execution evidence' if name.startswith('evidence/') else 'team handoff' if name.startswith('handoff/') else 'analytical experiment output')
        manifest.append({'path':name,'purpose':purpose,'change':'verified existing artifact (may replace only this CSV)' if name in ['dashboard_data/model_comparison.csv','dashboard_data/shap_importance.csv','dashboard_data/fairness_results.csv'] else 'new','schema':schema,'sha256':sha(p)})
    manifest_name='handoff/artifact_manifest.json'; writej(ROOT/manifest_name,{'model_sha256':HASH,'artifacts':manifest,'manifest_self':'not hashed to avoid recursion'})
    dest=ROOT/'Youssef_Integration_Package.zip'
    with zipfile.ZipFile(dest,'w',zipfile.ZIP_DEFLATED) as z:
        for n in FILES+extras+[manifest_name]: z.write(ROOT/n,n)
    with zipfile.ZipFile(dest) as z: assert z.testzip() is None
    print(f'PACKAGE READY: {dest} ({len(FILES)+len(extras)+1} files)',flush=True)

def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--skip-benchmark',action='store_true',help='Reuse completed genuine performance results for UI retry'); parser.add_argument('--package-only',action='store_true',help='Repackage after adding actual evidence screenshots'); args=parser.parse_args()
    if args.package_only: package(); return
    ctx=setup()
    if not args.skip_benchmark:
        (EV/'final_execution_log.txt').write_text('',encoding='utf-8'); benchmark(ctx)
    else:
        assert (O/'performance_results.json').is_file() and (O/'model_runtime.csv').is_file(), 'No completed benchmark to reuse'
    integration(ctx)
    freeze=subprocess.check_output([sys.executable,'-m','pip','freeze'],text=True); (O/'package_versions.txt').write_text(freeze,encoding='utf-8')
    handoff(); log('FINAL VALIDATION PASSED; all required checks and handoff generated.'); package()

if __name__=='__main__': main()
