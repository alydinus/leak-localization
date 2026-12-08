"""Reproduce the self-contained synthetic experiment, checkpoint and figures."""
from __future__ import annotations
import argparse
import hashlib
import importlib.metadata
import json
import platform
import time
from datetime import datetime, timezone
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.io import wavfile
from leakloc.config import load_config, resolve, seed_everything
from leakloc.eval.metrics import summarize_errors
from leakloc.eval.runner import evaluate_synthetic, load_synthetic
from leakloc.models.train import train_deep_gcc, evaluate_model_synthetic, load_trained_deep_gcc
from leakloc.sim.simulator import noise_banks
from leakloc.tdoa.baseline import GCCBaseline
from generate_synthetic import generate


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--config', default='configs/submission.yaml')
    ap.add_argument('--skip-training', action='store_true')
    args = ap.parse_args()
    cfg = load_config(args.config)
    torch.set_num_threads(2)
    seed_everything(cfg['seed'])
    out = resolve(cfg['deep_gcc']['out_dir'])
    out.mkdir(parents=True, exist_ok=True)
    figs = out / 'figures'
    figs.mkdir(exist_ok=True)
    start = time.perf_counter()
    checkpoint = out / 'best_model.pt'
    data = resolve(cfg['synthetic']['out_dir'])
    data.mkdir(parents=True, exist_ok=True)
    banks = noise_banks(cfg)
    if not args.skip_training:
        for split in ('train', 'val', 'test'):
            X, meta = generate(cfg, split, cfg['synthetic'][f'n_{split}'], banks)
            np.savez_compressed(data / f'{split}.npz', X=X)
            meta.to_csv(data / f'{split}_meta.csv', index=False)
            print(f'Generated {split}: {len(X)} pairs', flush=True)
        model, history = train_deep_gcc(cfg, save_path=checkpoint, samples_per_epoch=1500)
        pd.DataFrame(history).to_csv(out / 'history.csv', index=False)
    else:
        model = load_trained_deep_gcc(checkpoint)
    X, meta = load_synthetic(cfg, 'test')
    fs, band = cfg['signal']['fs'], cfg['signal']['band']
    frames = [evaluate_synthetic(X, meta, m, fs, band) for m in cfg['baseline']['methods']]
    frames.append(evaluate_model_synthetic(model, X, meta))
    results = pd.concat(frames, ignore_index=True)
    results.to_csv(out / 'test_predictions.csv', index=False)
    metrics = {m: summarize_errors(d.err_m) for m, d in results.groupby('method', sort=False)}
    nominal = {m: summarize_errors(d.err_nominal_c_m) for m, d in results.groupby('method', sort=False)}
    by_material = {m: {k: summarize_errors(d.err_m) for k, d in g.groupby('material')}
                   for m, g in results.groupby('method', sort=False)}
    latency = {}
    one = X[:1].astype(np.float32)
    bound = float(meta.iloc[0].spacing / meta.iloc[0].c)
    for name in metrics:
        estimator = GCCBaseline(fs, tuple(band), name) if name != 'deep_gcc' else model
        def infer():
            return (estimator.tdoa(one, bound) if name != 'deep_gcc'
                    else estimator.predict_tdoa(one, max_tau=bound))
        for _ in range(5):
            infer()
        times = []
        for _ in range(50):
            t = time.perf_counter()
            infer()
            times.append((time.perf_counter() - t) * 1000)
        latency[name] = {'median_ms': float(np.median(times)), 'p95_ms': float(np.percentile(times,95)), 'repeats':50}
    hist = pd.read_csv(out / 'history.csv')
    best_epoch = int(hist.loc[hist.val_score.idxmin(), 'epoch'])
    summary = {'scope':'Synthetic simulation only; no new real-recording validation',
               'created_utc':datetime.now(timezone.utc).isoformat(), 'seed':cfg['seed'],
               'config':cfg, 'metrics':metrics,'nominal_wave_speed_metrics':nominal,
               'by_material':by_material,'latency':latency,'best_epoch':best_epoch,
               'parameter_count':sum(p.numel() for p in model.parameters()),
               'checkpoint_sha256':hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
               'platform':platform.platform(),'python':platform.python_version(),
               'versions':{p:importlib.metadata.version(p) for p in ('numpy','scipy','pandas','matplotlib','torch','PyYAML')},
               'elapsed_seconds':time.perf_counter()-start}
    (out / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False})
    fig, ax = plt.subplots(figsize=(8,4.4))
    for m, group in results.groupby('method', sort=False):
        e = np.sort(group.err_m)
        ax.plot(e, np.arange(1,len(e)+1)/len(e),label=m.upper())
    ax.axvline(1,color='#888888',ls='--',label='1 m target')
    ax.set(xlabel='Absolute location error (m)',ylabel='Fraction of test scenarios',xlim=(0,15),ylim=(0,1))
    ax.legend(loc='lower right'); fig.tight_layout(); fig.savefig(figs/'error_cdf.png',dpi=180); plt.close(fig)
    fig, ax = plt.subplots(figsize=(8,4.4))
    bins = [-10,-5,0,5,10,15,20.01]
    snr_rows=[]
    for m, group in results.groupby('method',sort=False):
        vals=[]
        for a,b in zip(bins[:-1],bins[1:]):
            e=group[(group.snr_db>=a)&(group.snr_db<b)].err_m
            vals.append(float(e.median()))
            snr_rows.append({'method':m,'snr_low':a,'snr_high':b,'n':len(e),'median_m':float(e.median())})
        ax.plot([-7.5,-2.5,2.5,7.5,12.5,17.5],vals,marker='o',label=m.upper())
    pd.DataFrame(snr_rows).to_csv(out/'snr_bins.csv',index=False)
    ax.set(xlabel='SNR bin centre (dB)',ylabel='Median location error (m)',yscale='log')
    ax.legend(); fig.tight_layout(); fig.savefig(figs/'error_by_snr.png',dpi=180); plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(9,3.8))
    axes[0].plot(hist.epoch.iloc[1:],hist.train_loss.iloc[1:],marker='o')
    axes[0].set(xlabel='Training epoch',ylabel='Training loss')
    axes[1].plot(hist.epoch,hist.val_score,marker='o')
    axes[1].axvline(best_epoch,ls='--',color='#128277')
    axes[1].set(xlabel='Epoch (0 = initialized prior)',ylabel='Validation selection score')
    fig.tight_layout(); fig.savefig(figs/'training.png',dpi=180); plt.close(fig)
    # A fixed test example, not selected for its accuracy. PCM scaling is shared across channels.
    wav = X[0].T.astype(np.float32)
    wavfile.write(out/'example_pair.wav',fs,(wav/np.max(np.abs(wav))*30000).astype(np.int16))
    (out/'example_metadata.json').write_text(json.dumps(meta.iloc[0].to_dict(),indent=2),encoding='utf-8')
    fig, ax=plt.subplots(figsize=(8,3.8))
    t=np.arange(X.shape[-1])/fs
    ax.plot(t,X[0,0],label='Hydrophone 1',lw=.7)
    ax.plot(t,X[0,1],label='Hydrophone 2',lw=.7,alpha=.65)
    ax.set(xlabel='Time (s)',ylabel='Normalized amplitude',xlim=(0,.1)); ax.legend()
    fig.tight_layout(); fig.savefig(figs/'signals.png',dpi=180); plt.close(fig)
    print(json.dumps({'metrics':metrics,'best_epoch':best_epoch,'latency':latency},indent=2),flush=True)


if __name__ == '__main__':
    main()
