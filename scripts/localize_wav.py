"""Estimate location per analysis window from a synchronous stereo WAV file."""
import argparse
import json
import numpy as np
import pandas as pd
from scipy.io import wavfile
from leakloc.tdoa.baseline import GCCBaseline
from leakloc.physics import tdoa_to_position


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('wav')
    ap.add_argument('--spacing',type=float,required=True,help='Sensor spacing in metres')
    ap.add_argument('--speed',type=float,required=True,help='Calibrated wave speed in m/s')
    ap.add_argument('--method',choices=['cc','phat','scot','deep_gcc'],default='cc')
    ap.add_argument('--checkpoint',default='results/submission/best_model.pt')
    ap.add_argument('--output',default='results/submission/wav_predictions.csv')
    args=ap.parse_args()
    if not np.isfinite(args.spacing) or not np.isfinite(args.speed) or min(args.spacing,args.speed)<=0:
        ap.error('spacing and speed must be positive finite values')
    fs,x=wavfile.read(args.wav)
    if fs!=8000 or x.ndim!=2 or x.shape[1]!=2 or len(x)<4096:
        ap.error('Expected stereo WAV at 8000 Hz with at least 4096 samples')
    x=x.astype(np.float32)
    if not np.isfinite(x).all() or np.max(np.abs(x))==0:
        ap.error('Input must contain finite, non-silent samples')
    x/=np.max(np.abs(x))
    if args.method=='deep_gcc':
        import torch
        from leakloc.models.train import load_trained_deep_gcc
        torch.set_num_threads(2)
        model=load_trained_deep_gcc(args.checkpoint)
    else:
        model=GCCBaseline(weighting=args.method)
    rows=[]
    for i in range(0,len(x)-4096+1,2048):
        pair=x[i:i+4096].T.copy()
        tau=float((model.predict_tdoa(pair,max_tau=args.spacing/args.speed) if args.method=='deep_gcc'
                   else model.tdoa(pair,max_tau=args.spacing/args.speed))[0])
        rows.append({'time_s':i/fs,'tau_s':tau,'position_m':float(np.clip(tdoa_to_position(tau,args.spacing,args.speed),0,args.spacing))})
    from pathlib import Path
    out=Path(args.output); out.parent.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(rows).to_csv(out,index=False)
    print(json.dumps({'method':args.method,'windows':len(rows),'median_position_m':float(np.median([r['position_m'] for r in rows])),
                      'output':str(out),'scope':'Location conditional on an existing leak; this is not a leak-presence detector.'},indent=2))


if __name__=='__main__':
    main()
