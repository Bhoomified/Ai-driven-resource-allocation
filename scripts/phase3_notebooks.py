"""Generate research notebooks backed by the same tested Python modules."""
import nbformat as nb
from pathlib import Path

dest = Path("colab/phase3")
dest.mkdir(exist_ok=True,parents=True)
bootstrap = """import os, subprocess, sys
from pathlib import Path
repo = "https://github.com/Bhoomified/Ai-driven-resource-allocation.git"
branch = "phase3-research-upgrade"
if not Path("phase3/study.py").exists():
    if not Path("kubecast-checkout").exists():
        subprocess.run(["git","clone","--branch",branch,"--depth","1",repo,"kubecast-checkout"],check=True)
    os.chdir("kubecast-checkout")
sys.path.insert(0,str(Path.cwd()))
if 'google.colab' in sys.modules:
    subprocess.run([sys.executable,"-m","pip","install","-q","-r","requirements.txt","scikit-learn"],check=True)
import pandas as pd, numpy as np
from phase3.study import ROOT,TRAIN,TEST,END,features,capacity
from datetime import datetime, timezone
work = ROOT/'results/runs'/datetime.now(timezone.utc).strftime('nb-%Y%m%dT%H%M%S.%fZ')
work.mkdir(parents=True)
os.environ["KC_RUN"]=str(work)
published=ROOT/'results/phase3'
app='azure_app1'
trace=pd.read_csv(ROOT/f'data/processed/{app}.csv',parse_dates=['ts'])
assert len(trace)==END and trace.ts.diff().dropna().eq(pd.Timedelta(minutes=1)).all()
print(sys.version,work,trace.ts.min(),trace.ts.max())"""
tasks=[
("Data validation","Inspect the causal lag matrix and validate the processed trace.", """import hashlib,json
assert hashlib.sha256((ROOT/f'data/processed/{app}.csv').read_bytes()).hexdigest()==json.loads((published/'data.json').read_text())[app]['sha256']
result=features(trace.y.values,10).iloc[1440:TRAIN-10]
assert result.notna().all().all()
result.iloc[:240].plot(y=['now','mean','yesterday'])"""),
("LightGBM","Fit direct quantiles and inspect the error versus lead time.", """subprocess.run([sys.executable,'-m','phase3.study'],check=True)
result=pd.read_csv(work/'forecast.csv')
result.groupby(['horizon','model']).wape.mean().unstack().plot()"""),
("Sequence models","Compare validation-selected checkpoints on historical applications and sequence transfer.", """(work/'azure_app0').mkdir()
for i in range(5):
    (work/f'azure_app{i}').mkdir(exist_ok=True)
subprocess.run([sys.executable,'-m','phase3.study'],check=True)
subprocess.run([sys.executable,'-m','phase3.sequence'],check=True)
result=pd.read_csv(work/'sequence.csv')
result.pivot(index='app',columns='model',values='wape').plot.bar()"""),
("Chronos zero shot","Requires access to Hugging Face. This optional zero-shot probe has no fine-tuned checkpoint.", """subprocess.run([sys.executable,'-m','pip','install','chronos-forecasting'],check=True)
from models.chronos.src.chronos_model import ChronosBolt
origins=np.arange(TEST,END-10,60)
p=ChronosBolt().predict_batch(trace.y.values,trace.ts,origins)
assert p.shape==(len(origins),10,6)
result=pd.DataFrame(dict(origin=trace.ts.values[origins],median=p[:,-1,1],actual=trace.y.values[origins+10]))
result.plot(x='origin')"""),
("Calibration and selection","Compare historical coverage with the nominal central 80% band. App 4 excludes LightGBM from selection.", """result=pd.read_csv(published/'sequence.csv')
result['coverage_gap']=result.coverage80-.8
result.groupby('model').coverage_gap.mean().plot.bar()"""),
("Readiness","Replay training-derived capacity and a two-minute startup using causal persistence.", """from phase3.control import simulate
load=trace.y.values[TEST:]/capacity(trace.y.values)
result=pd.DataFrame(simulate(load,load,load,'Readiness',np.full(len(load),2)),columns=['ready','pending','allocated','target','shortage','change'])
result.iloc[:120].plot(y=['ready','pending','target'])"""),
("Safe Q learning","Fit a constrained table on training observations. Compare the stored matched benchmark.", """from phase3.control import learn
q=learn(trace.y.values[:TRAIN]/capacity(trace.y.values))
np.save(work/'q.npy',q)
result=pd.read_csv(published/'runs.csv').query("scenario=='base' and policy in ['SafeQ','Q','Untrained']")
result.groupby('policy').shortage_rate.mean().plot.bar()"""),
("Paired effects","Inspect paired differences and regenerate the two paper figures.", """import shutil
for f in ['summary.csv','forecast.csv']:
    shutil.copy(published/f,work/f)
subprocess.run([sys.executable,'-m','phase3.figures'],check=True)
result=pd.read_csv(published/'effects.csv').query("metric=='shortage_rate' and scenario=='base'")
result.plot.bar(x='baseline',y='difference')"""),
("Demonstration","Export the self-contained replay and compare base scenario allocations.", """import shutil
shutil.copy(published/'dashboard.html',work)
result=pd.read_csv(published/'summary.csv').query("scenario=='base'")
result.plot.scatter(x='pod_minutes',y='shortage_rate')
from IPython.display import FileLink,display
display(FileLink(str((work/'dashboard.html').relative_to(ROOT))))""")]
for n,(title,goal,code) in enumerate(tasks,1):
    book=nb.v4.new_notebook(cells=[
        nb.v4.new_markdown_cell(f"# {title}\n{goal}\n\n## Environment and trace\nUse the repository root or start in Colab. Adjust repo and branch before cloning."),
        nb.v4.new_code_cell(bootstrap),
        nb.v4.new_markdown_cell("## Analysis"),
        nb.v4.new_code_cell(code),
        nb.v4.new_markdown_cell("## Export\nSave the displayed directory before disconnecting. For access failures check the branch and model host. Restart the kernel after dependency conflicts."),
        nb.v4.new_code_cell("result.to_csv(work/'analysis.csv',index=False)\nprint(work)\nresult.head()")])
    nb.validate(book)
    nb.write(book,dest/f'{n:02d}_{title.replace(" ","_")}.ipynb')
