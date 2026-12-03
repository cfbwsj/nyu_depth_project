#!/usr/bin/env python3
"""Render tracked presentation assets from an already selected run and test evaluation."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.patches import Rectangle
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.data import NYUDepthDataset


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,required=True)
    p.add_argument('--evaluation',type=Path,required=True)
    p.add_argument('--data',type=Path,required=True)
    a=p.parse_args()
    rows=list(csv.DictReader((a.run/'history.csv').open()))
    result=json.loads((a.evaluation/'metrics.json').read_text())
    epoch=result['checkpoint_epoch']
    best=next(r for r in rows if int(r['epoch'])==epoch)
    assets=ROOT/'docs/assets'; reports=ROOT/'reports'
    assets.mkdir(exist_ok=True); reports.mkdir(exist_ok=True)
    plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False})
    fig,axs=plt.subplots(1,3,figsize=(15,4.2),layout='constrained')
    x=[int(r['epoch']) for r in rows]
    axs[0].plot(x,[float(r['train_loss']) for r in rows],label='Train (augmentation)',color='#2563eb')
    axs[0].plot(x,[float(r['val_loss']) for r in rows],label='Validation',color='#f97316');axs[0].legend()
    axs[0].set(title='Composite loss',ylabel='Loss')
    axs[1].plot(x,[float(r['val_rmse']) for r in rows],color='#2563eb')
    axs[1].scatter(epoch,float(best['val_rmse']),color='#16a34a',zorder=4)
    axs[1].set(title=f'Best validation RMSE: {float(best["val_rmse"]):.4f} m',ylabel='RMSE (m)')
    axs[2].plot(x,[100*float(r['val_delta1']) for r in rows],color='#16a34a')
    axs[2].set(title='Validation delta1',ylabel='Valid pixels (%)')
    for ax in axs:
        ax.axvline(epoch,color='#64748b',ls='--',alpha=.7);ax.set_xlabel('Epoch');ax.grid(alpha=.2)
    fig.suptitle('Depth Anything V2 Large | 715 train / 80 validation | selected epoch 18',fontsize=14)
    fig.savefig(assets/'training.png',dpi=160);plt.close(fig)
    ds=NYUDepthDataset(a.data,'test')
    fig=plt.figure(figsize=(14,10.5),layout='constrained');gs=fig.add_gridspec(4,4,height_ratios=[1,1,1,.06])
    for row in range(3):
        d=ds[row]; directory=a.evaluation/f'sample_{row:02d}'
        meta=json.loads((directory/'sample.json').read_text());assert meta['name']==d['name']
        pred=np.load(directory/'depth_m.npy');gt=d['depth'][0].numpy()
        imgs=[d['rgb'].permute(1,2,0).numpy(),gt,pred,np.where(d['valid'][0].numpy(),abs(gt-pred),np.nan)]
        for col,im in enumerate(imgs):
            ax=fig.add_subplot(gs[row,col]); ax.set_xticks([]);ax.set_yticks([])
            if col==0: ax.imshow(im)
            else: ax.imshow(im,cmap='inferno' if col==3 else 'magma',vmin=0 if col==3 else .1,vmax=2 if col==3 else 10)
            if col==3: ax.add_patch(Rectangle((41,45),560,426,fill=False,edgecolor='#22d3ee',lw=.7))
            if row==0: ax.set_title(['RGB','Ground truth (m)','Prediction (m)','Absolute error (m)'][col])
            if col==0: ax.set_xlabel(f'{d["name"]} | RMSE {meta["metrics"]["rmse"]:.3f} m')
    fig.colorbar(plt.cm.ScalarMappable(norm=Normalize(.1,10),cmap='magma'),cax=fig.add_subplot(gs[3,1:3]),orientation='horizontal',label='Shared depth scale (m)',extend='max')
    fig.colorbar(plt.cm.ScalarMappable(norm=Normalize(0,2),cmap='inferno'),cax=fig.add_subplot(gs[3,3]),orientation='horizontal',label='Error (m)',extend='max')
    fig.suptitle('First 3 held-out test images | epoch 18 | cyan box: evaluation crop',fontsize=14)
    fig.savefig(assets/'predictions.png',dpi=140);plt.close(fig)
    result['model'].pop('model_dir',None);result['checkpoint']='local best.pt; weights excluded from Git'
    h=hashlib.sha256()
    with (a.run/'best.pt').open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
    result['checkpoint_sha256']=h.hexdigest()
    result['selection']={'criterion':'minimum validation RMSE','epoch':epoch,'validation':best,'training_epochs':len(rows),'test_used_for_selection':False}
    (reports/'results.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
    shutil.copyfile(a.run/'history.csv',reports/'history.csv')
    shutil.copyfile(a.evaluation/'per_image.csv',reports/'test_per_image.csv')
    print(json.dumps(result['metrics'],indent=2))

if __name__=='__main__':main()
