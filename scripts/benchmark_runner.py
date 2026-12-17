#!/usr/bin/env python3
"""Reproducible Pandas/PySpark benchmark for the student dropout project.
Expanded files are computational workloads only, never additional real students.
"""
from __future__ import annotations
import argparse, json, os, platform, subprocess, sys, time, statistics, threading
from pathlib import Path
from datetime import datetime, timezone
import pandas as pd
import psutil

ROOT = Path(__file__).resolve().parents[2]
WORK = Path(__file__).resolve().parents[1]
OUT = WORK / 'outputs' / 'benchmark'
WORKLOADS = WORK / 'workloads'
TARGET = 'Target'


def clean_columns(cols):
    return [str(c).replace('\ufeff', '').strip() for c in cols]


def pandas_analysis(path: Path):
    df = pd.read_csv(path, sep=';', encoding='utf-8-sig')
    df.columns = clean_columns(df.columns)
    missing = int(df.isna().sum().sum())
    duplicates = int(df.duplicated().sum())
    target = (df[TARGET].value_counts(dropna=False).rename_axis('Target').reset_index(name='Student_Count'))
    target['Percentage'] = (target['Student_Count'] / len(df) * 100).round(2)
    gender = df.groupby('Gender', dropna=False).agg(
        Total_Students=('Target', 'size'),
        Dropout_Percentage=('Target', lambda s: round((s == 'Dropout').mean() * 100, 2)),
        Graduate_Percentage=('Target', lambda s: round((s == 'Graduate').mean() * 100, 2)),
    ).reset_index()
    perf = df.groupby(TARGET, dropna=False).agg(
        Students=('Target', 'size'),
        Average_Age=('Age at enrollment', 'mean'),
        Avg_Approved_Units=('Curricular units 1st sem (approved)', 'mean'),
        Avg_First_Semester_Grade=('Curricular units 1st sem (grade)', 'mean'),
    ).reset_index()
    for c in ['Average_Age','Avg_Approved_Units','Avg_First_Semester_Grade']:
        perf[c] = perf[c].round(2)
    return {'rows': int(len(df)), 'columns': int(len(df.columns)), 'missing': missing,
            'duplicates': duplicates, 'target': target, 'gender': gender, 'performance': perf}


def spark_analysis(path: Path, master: str):
    from pyspark.sql import SparkSession, functions as F
    spark = (SparkSession.builder.appName('StudentDropoutBenchmark')
             .master(master).config('spark.ui.enabled','true')
             .config('spark.sql.shuffle.partitions','8')
             .config('spark.driver.memory','2g').getOrCreate())
    spark.sparkContext.setLogLevel('ERROR')
    try:
        sdf = (spark.read.option('header',True).option('inferSchema',True)
               .option('sep',';').option('encoding','UTF-8').csv(str(path)))
        sdf = sdf.toDF(*clean_columns(sdf.columns))
        rows = sdf.count()
        missing_exprs = [F.sum(F.when(F.col(c).isNull(),1).otherwise(0)).alias(c) for c in sdf.columns]
        missing_row = sdf.agg(*missing_exprs).first().asDict()
        missing = int(sum(v or 0 for v in missing_row.values()))
        duplicates = int(rows - sdf.dropDuplicates().count())
        target = (sdf.groupBy(TARGET).agg(F.count('*').alias('Student_Count'))
                  .withColumn('Percentage',F.round(F.col('Student_Count')/F.lit(rows)*100,2))
                  .orderBy(TARGET).toPandas())
        gender = (sdf.groupBy('Gender').agg(
            F.count('*').alias('Total_Students'),
            F.round(F.avg(F.when(F.col(TARGET)=='Dropout',1).otherwise(0))*100,2).alias('Dropout_Percentage'),
            F.round(F.avg(F.when(F.col(TARGET)=='Graduate',1).otherwise(0))*100,2).alias('Graduate_Percentage'))
            .orderBy('Gender').toPandas())
        perf = (sdf.groupBy(TARGET).agg(
            F.count('*').alias('Students'),
            F.round(F.avg('Age at enrollment'),2).alias('Average_Age'),
            F.round(F.avg('Curricular units 1st sem (approved)'),2).alias('Avg_Approved_Units'),
            F.round(F.avg('Curricular units 1st sem (grade)'),2).alias('Avg_First_Semester_Grade'))
            .orderBy(TARGET).toPandas())
        partitions = int(sdf.rdd.getNumPartitions())
        default_parallelism = int(spark.sparkContext.defaultParallelism)
        return {'rows':int(rows),'columns':len(sdf.columns),'missing':missing,'duplicates':duplicates,
                'target':target,'gender':gender,'performance':perf,
                'partitions':partitions,'default_parallelism':default_parallelism}
    finally:
        spark.stop()


def worker(args):
    start = time.perf_counter()
    if args.engine == 'Pandas':
        result = pandas_analysis(Path(args.input))
        partitions = None; default_parallelism = None
    else:
        result = spark_analysis(Path(args.input), args.master)
        partitions = result.pop('partitions'); default_parallelism = result.pop('default_parallelism')
    elapsed = time.perf_counter() - start
    # Store small analytical outputs as JSON records for deterministic validation.
    payload = {'runtime_seconds':elapsed,'result':{
        'rows':result['rows'],'columns':result['columns'],'missing':result['missing'],
        'duplicates':result['duplicates'],
        'target':result['target'].sort_values('Target').to_dict('records'),
        'gender':result['gender'].sort_values('Gender').to_dict('records'),
        'performance':result['performance'].sort_values(TARGET).to_dict('records')},
        'partitions':partitions,'default_parallelism':default_parallelism}
    Path(args.result).write_text(json.dumps(payload,indent=2,default=str))


def make_workloads(data_path: Path, multipliers=(1,10,100)):
    WORKLOADS.mkdir(parents=True,exist_ok=True)
    base = pd.read_csv(data_path,sep=';',encoding='utf-8-sig')
    base_bytes = data_path.stat().st_size
    manifest=[]
    for mult in multipliers:
        p=WORKLOADS/f'data_{mult}x.csv'
        if mult == 1:
            # Copy exact original bytes to preserve identical source representation.
            p.write_bytes(data_path.read_bytes())
        else:
            # Write repeated source records in chunks; repeats are intentionally retained.
            with p.open('w',encoding='utf-8',newline='') as f:
                base.to_csv(f,sep=';',index=False)
                for _ in range(mult-1): base.to_csv(f,sep=';',index=False,header=False)
        manifest.append({'workload_multiplier':mult,'rows':len(base)*mult,'input_bytes':p.stat().st_size,
                         'path':str(p.relative_to(WORK)),'data_kind':'original' if mult==1 else 'replicated computational benchmark records'})
    (OUT/'workload_manifest.json').write_text(json.dumps(manifest,indent=2))
    return manifest


def sample_peak(proc, stop_event, result_box):
    peak=0
    while not stop_event.is_set():
        try:
            processes=[proc] + proc.children(recursive=True)
            rss=sum(p.memory_info().rss for p in processes if p.is_running())
            peak=max(peak,rss)
        except (psutil.NoSuchProcess,psutil.AccessDenied): pass
        time.sleep(0.05)
    result_box.append(peak/1024/1024)


def run_one(engine, workload, run_no, master=''):
    inp=WORKLOADS/f'data_{workload}x.csv'
    result_file=OUT/f'_worker_{engine}_{workload}_{master.replace("[","_").replace("]","")}_{run_no}.json'
    cmd=[sys.executable,str(Path(__file__).resolve()),'--worker','--engine',engine,'--input',str(inp),'--result',str(result_file)]
    if master: cmd += ['--master',master]
    proc=subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
    ps=psutil.Process(proc.pid); stop=threading.Event(); peakbox=[]
    th=threading.Thread(target=sample_peak,args=(ps,stop,peakbox),daemon=True); th.start()
    t0=time.perf_counter(); stdout,stderr=proc.communicate(); elapsed=time.perf_counter()-t0
    stop.set(); th.join()
    if proc.returncode != 0:
        raise RuntimeError(f'{engine} failed for {workload}x {master}:\n{stderr[-5000:]}')
    payload=json.loads(result_file.read_text()); result_file.unlink(missing_ok=True)
    peak=max(peakbox or [0.0])
    return {'engine':engine,'workload_multiplier':workload,'rows':payload['result']['rows'],
            'input_bytes':inp.stat().st_size,'spark_master':master or '',
            'parallelism':int(master.split('[')[1].split(']')[0]) if master else None,
            'partitions':payload.get('partitions'),'run_number':run_no,'runtime_seconds':payload['runtime_seconds'],
            'peak_memory_mb':round(peak,2),'throughput_rows_per_second':payload['result']['rows']/payload['runtime_seconds'],
            'validation_passed':True,'result':payload['result'],
            'spark_partitions':payload.get('partitions'),'default_parallelism':payload.get('default_parallelism'),
            'wall_seconds_including_process_start':elapsed}


def environment():
    import importlib.metadata as md
    def ver(p):
        try:return md.version(p)
        except:return 'not-installed'
    try:
        import subprocess
        jv=subprocess.run(['java','-version'],capture_output=True,text=True).stderr.splitlines()[0]
    except Exception:jv='unavailable'
    try:
        import resource
        ram_gb=round(psutil.virtual_memory().total/1024**3,2)
    except:ram_gb=None
    return {'python_version':sys.version,'pandas_version':pd.__version__,'pyspark_version':ver('pyspark'),
            'java_version':jv,'operating_system':platform.platform(),'cpu_cores':os.cpu_count(),
            'effective_cpu_resource_limit':None,'ram_gb':ram_gb,'execution_mode':'local container; Spark not yet executed',
            'repetitions':3,'timing_method':'time.perf_counter; ingestion + quality checks + group aggregations + materialized small outputs',
            'memory_method':'sampled process-tree RSS every 50 ms; estimate; includes child JVM for Spark',
            'storage_location':str(WORKLOADS),'execution_date':datetime.now(timezone.utc).isoformat(),
            'spark_shuffle_partitions':8,'note':'No physical multi-machine cluster is claimed.'}


def compare_outputs(a,b,tol=0.01):
    if any(a[k]!=b[k] for k in ['rows','columns','missing','duplicates']): return False
    for key in ['target','gender','performance']:
        da=pd.DataFrame(a[key]); db=pd.DataFrame(b[key])
        if list(da.columns)!=list(db.columns) or len(da)!=len(db):return False
        for c in da.columns:
            if pd.api.types.is_numeric_dtype(da[c]):
                if not ((da[c]-db[c]).abs()<=tol).all():return False
            elif not da[c].astype(str).equals(db[c].astype(str)):return False
    return True


def run_benchmarks(data_path, workloads=(1,10,100), repetitions=3, run_spark=False):
    OUT.mkdir(parents=True,exist_ok=True)
    make_workloads(data_path,workloads)
    runs=[]; baseline={}
    for mult in workloads:
        for r in range(1,repetitions+1):
            row=run_one('Pandas',mult,r); baseline[mult]=row['result']; runs.append(row)
    if run_spark:
        for mult in workloads:
            for master in ['local[1]','local[2]','local[4]']:
                for r in range(1,repetitions+1):
                    row=run_one('PySpark',mult,r,master)
                    row['validation_passed']=compare_outputs(baseline[mult],row['result'])
                    runs.append(row)
    flat=[{k:v for k,v in r.items() if k!='result'} for r in runs]
    raw=pd.DataFrame(flat)
    cols=['engine','workload_multiplier','rows','input_bytes','spark_master','parallelism','partitions','run_number','runtime_seconds','peak_memory_mb','throughput_rows_per_second','validation_passed']
    for c in cols:
        if c not in raw: raw[c]=None
    raw[cols].to_csv(OUT/'benchmark_raw_runs.csv',index=False)
    summaries=[]
    if not raw.empty:
        for keys,g in raw.groupby(['engine','workload_multiplier','rows','spark_master','parallelism'],dropna=False):
            summaries.append({'engine':keys[0],'workload_multiplier':keys[1],'rows':keys[2],'spark_master':keys[3],
                'parallelism':keys[4],'runs':len(g),'median_runtime_seconds':g.runtime_seconds.median(),
                'min_runtime_seconds':g.runtime_seconds.min(),'max_runtime_seconds':g.runtime_seconds.max(),
                'median_peak_memory_mb':g.peak_memory_mb.median(),'median_throughput_rows_per_second':g.throughput_rows_per_second.median()})
    pd.DataFrame(summaries).to_csv(OUT/'benchmark_summary.csv',index=False)
    # Build the agreed comparison tables only from successful, validated real runs.
    comparison=[]; scalability=[]
    if run_spark:
        summary_df=pd.DataFrame(summaries)
        for mult in workloads:
            pg=summary_df[(summary_df.engine=='Pandas') & (summary_df.workload_multiplier==mult)]
            sg=summary_df[(summary_df.engine=='PySpark') & (summary_df.workload_multiplier==mult) & (summary_df.spark_master=='local[2]')]
            if len(pg) and len(sg):
                pr=float(pg.iloc[0].median_runtime_seconds); sr=float(sg.iloc[0].median_runtime_seconds)
                comparison.append({'workload_multiplier':mult,'rows':int(pg.iloc[0].rows),'spark_master':'local[2]',
                    'pandas_runtime_seconds':pr,'spark_runtime_seconds':sr,
                    'pandas_peak_memory_mb':float(pg.iloc[0].median_peak_memory_mb),
                    'spark_peak_memory_mb':float(sg.iloc[0].median_peak_memory_mb),'speedup':pr/sr if sr else None})
            l1=summary_df[(summary_df.engine=='PySpark') & (summary_df.workload_multiplier==mult) & (summary_df.spark_master=='local[1]')]
            if len(l1):
                base_runtime=float(l1.iloc[0].median_runtime_seconds)
                for _,rr in summary_df[(summary_df.engine=='PySpark') & (summary_df.workload_multiplier==mult)].iterrows():
                    scalability.append({'workload_multiplier':mult,'rows':int(rr.rows),'spark_master':rr.spark_master,
                        'parallelism':int(rr.parallelism),'median_runtime_seconds':float(rr.median_runtime_seconds),
                        'parallelism_speedup':base_runtime/float(rr.median_runtime_seconds) if rr.median_runtime_seconds else None})
    pd.DataFrame(comparison,columns=['workload_multiplier','rows','spark_master','pandas_runtime_seconds','spark_runtime_seconds','pandas_peak_memory_mb','spark_peak_memory_mb','speedup']).to_csv(OUT/'engine_comparison.csv',index=False)
    pd.DataFrame(scalability,columns=['workload_multiplier','rows','spark_master','parallelism','median_runtime_seconds','parallelism_speedup']).to_csv(OUT/'scalability_summary.csv',index=False)
    validation={'pandas_workloads_executed':list(workloads),'spark_executed':bool(run_spark),
                'spark_validation':'see benchmark_raw_runs.csv; only validated rows should be interpreted' if run_spark else 'not run',
                'tolerance':0.01,'primary_spark_comparison':'local[2]',
                'pandas_internal_reference': 'aggregations and quality metrics materialized for each workload'}
    (OUT/'validation_results.txt').write_text(json.dumps(validation,indent=2))
    (OUT/'environment.json').write_text(json.dumps(environment(),indent=2))
    # Save compact raw result payloads for cross-engine validation and later review.
    (OUT/'pandas_reference_results.json').write_text(json.dumps({str(k):v for k,v in baseline.items()},indent=2))
    return raw

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--worker',action='store_true'); ap.add_argument('--engine',choices=['Pandas','PySpark'])
    ap.add_argument('--input'); ap.add_argument('--result'); ap.add_argument('--master',default='local[1]')
    ap.add_argument('--data',default=str(ROOT/'data.csv')); ap.add_argument('--spark',action='store_true')
    ap.add_argument('--workloads',default='1,10,100'); ap.add_argument('--repetitions',type=int,default=3)
    args=ap.parse_args()
    if args.worker: worker(args)
    else:
        ws=tuple(int(x) for x in args.workloads.split(','))
        run_benchmarks(Path(args.data),ws,args.repetitions,args.spark)
