"""Run the included stereo-WAV example with its exact simulator geometry."""
import json
import subprocess
import sys
from pathlib import Path
root=Path(__file__).resolve().parents[1]
meta=json.loads((root/'results/submission/example_metadata.json').read_text())
print(f"Synthetic ground truth: {meta['x_leak']:.4f} m from sensor 1",flush=True)
for method in ('cc','deep_gcc'):
    subprocess.run([sys.executable,str(root/'scripts/localize_wav.py'),
        str(root/'results/submission/example_pair.wav'),'--spacing',str(meta['spacing']),
        '--speed',str(meta['c']),'--method',method,
        '--checkpoint',str(root/'results/submission/best_model.pt'),
        '--output',str(root/f'results/submission/demo_{method}.csv')],check=True,cwd=root)
