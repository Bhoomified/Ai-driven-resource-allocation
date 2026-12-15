"""Rebuild the two extension notebooks."""

from pathlib import Path
import nbformat as nb

init = """from pathlib import Path
import os, subprocess, sys
repo='https://github.com/Bhoomified/Ai-driven-resource-allocation.git'
branch='phase3-research-upgrade'
if not Path('results/extension').exists():
    if not Path('kc-extension').exists():
        subprocess.run(['git','clone','--depth','1','--branch',branch,repo,'kc-extension'],check=True)
    os.chdir('kc-extension')
import numpy as np, pandas as pd
base=Path('results/extension')"""
analysis = """import hashlib, json
manifest=json.loads((base/'extension.json').read_text())
for f,checksum in manifest['files'].items():
    assert hashlib.sha256((base/f).read_bytes()).hexdigest()==checksum, f
scores=pd.read_csv(base/'transfer.csv')
display(scores.query("horizon==10").pivot(index='model',columns=['setting','source'],values='wape'))
pd.read_csv(base/'policies.csv').groupby('policy').shortage_rate.mean().plot.bar()"""
training = """import torch
from torch import nn
torch.manual_seed(42)
device='cuda' if torch.cuda.is_available() else 'cpu'
print(torch.__version__,device,torch.backends.cudnn.version())
model=nn.GRU(1,32,batch_first=True).to(device)
head=nn.Linear(32,1).to(device)
params=list(model.parameters())+list(head.parameters())
optim=torch.optim.AdamW(params,lr=.003)
checkpoint=Path(os.getenv('KC_CHECKPOINT','results/runs/resume-gru.pt'))
checkpoint.parent.mkdir(exist_ok=True,parents=True)
start=0
if checkpoint.exists():
    state=torch.load(checkpoint,map_location=device,weights_only=True)
    model.load_state_dict(state['model'])
    head.load_state_dict(state['head'])
    optim.load_state_dict(state['optim'])
    start=state['next_epoch']
def data(begin,end):
    xs,ys=[],[]
    for i in range(5):
        a=pd.read_csv(f'data/processed/azure_app{i}.csv').y.to_numpy()
        t=np.arange(max(29,begin),end-10,6)
        x=a[t[:,None]+np.arange(-29,1)]
        scale=x.mean(1).clip(min=1)
        xs.append(x/scale[:,None])
        ys.append(a[t+10]/scale)
    return [torch.tensor(np.concatenate(items),device=device,dtype=torch.float32) for items in (xs,ys)]
x,y=data(0,12960)
vx,vy=data(12960,15840)
def predict(z):
    return head(model(z.unsqueeze(-1))[0][:,-1]).flatten()
for epoch in range(start,int(os.getenv('KC_EPOCHS','20'))):
    torch.manual_seed(42+epoch)
    for idx in torch.randperm(len(x),device=device).split(256):
        optim.zero_grad()
        loss=(predict(x[idx])-y[idx]).abs().mean()
        loss.backward()
        nn.utils.clip_grad_norm_(params,1.)
        optim.step()
    with torch.no_grad():
        val=(predict(vx)-vy).abs().mean().item()
    print(epoch+1,val)
    torch.save(dict(model=model.state_dict(),head=head.state_dict(),optim=optim.state_dict(),next_epoch=epoch+1,val=val), checkpoint.with_suffix('.tmp'))
    checkpoint.with_suffix('.tmp').replace(checkpoint)"""
for name, title, code in [
    (
        "10_Transfer",
        "Validate reference checksums and compare transfer protocols. Requires pandas and matplotlib.",
        analysis,
    ),
    (
        "11_Resume_GRU",
        "Optional GPU training. Set KC_CHECKPOINT to a persistent path before running. Requires PyTorch and pandas. Repeat to resume. This ten-minute GRU reports validation errors only and is separate from the paper tables.",
        training,
    ),
]:
    book = nb.v4.new_notebook(
        cells=[
            nb.v4.new_markdown_cell("# " + title),
            nb.v4.new_code_cell(init),
            nb.v4.new_code_cell(code),
        ]
    )
    nb.validate(book)
    nb.write(book, Path("colab/phase3") / (name + ".ipynb"))
