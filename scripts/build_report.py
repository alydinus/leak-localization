"""Build the final PDF directly from the recorded experiment, without invented results."""
import json
from pathlib import Path
from xml.sax.saxutils import escape
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.units import mm
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak, Preformatted

ROOT=Path(__file__).resolve().parents[1]
R=ROOT/'results/submission'
S=json.loads((R/'summary.json').read_text())
M=S['metrics']
OUT=ROOT/'submission'; OUT.mkdir(exist_ok=True)
styles=getSampleStyleSheet()
styles.add(ParagraphStyle(name='CoverTitle',fontName='Helvetica-Bold',fontSize=28,leading=34,textColor=colors.HexColor('#102D3B'),spaceAfter=24))
styles.add(ParagraphStyle(name='Copy',fontName='Helvetica',fontSize=10,leading=14,spaceAfter=10))
styles.add(ParagraphStyle(name='Caption2',fontSize=9,leading=12,textColor=colors.HexColor('#465965'),spaceAfter=12))
styles.add(ParagraphStyle(name='Code2',fontName='Courier',fontSize=8,leading=11,backColor=colors.HexColor('#EDF3F6'),borderPadding=9,spaceAfter=12))
story=[]
def p(t): story.append(Paragraph(t,styles['Copy']))
def h(t): story.append(Paragraph(t,styles['Heading1'])); story.append(Spacer(1,6))
def sub(t): story.append(Paragraph(t,styles['Heading2']))
def page(): story.append(PageBreak())
def fig(name,caption,width=168):
    im=Image(str(R/'figures'/name)); im.drawHeight=im.imageHeight/im.imageWidth*width*mm; im.drawWidth=width*mm
    story.append(im); story.append(Paragraph(caption,styles['Caption2']))
def table(rows,widths):
    rows=[[Paragraph(str(x),styles['Caption2']) for x in row] for row in rows]
    t=Table(rows,colWidths=[w*mm for w in widths],repeatRows=1)
    t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#DCEBEF')),('VALIGN',(0,0),(-1,-1),'TOP'),('BOTTOMPADDING',(0,0),(-1,-1),4),('TOPPADDING',(0,0),(-1,-1),4),('LINEBELOW',(0,0),(-1,0),.7,colors.HexColor('#128277')),('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.white,colors.HexColor('#F4F7F9')])]))
    story.append(t); story.append(Spacer(1,12))

story.append(Spacer(1,28*mm))
story.append(Paragraph('Leak localization with<br/>hydrophone pairs',styles['CoverTitle']))
p('<b>Classical GCC and a compact Deep-GCC model</b>')
story.append(Spacer(1,12*mm))
table([['Author','Alykulov Alydin'],['Group','COMSE-23'],['Course','AI'],['Instructor','Dr. Tauheed Khan'],['Submission date','8 December 2026']],[42,126])
sub('Abstract')
p(f'This project estimates the position of a leak between two hydrophones from the time difference of arrival of acoustic signals. A reproducible Python simulator supplies labelled signals for classical cross-correlation (CC), GCC-PHAT, GCC-SCOT and a compact neural Deep-GCC model. The experiment uses 1,500 training, 300 validation and 600 independent test scenarios. CC achieves {M["cc"]["within_1m"]:.1%} within 1 m, compared with {M["deep_gcc"]["within_1m"]:.1%} for Deep-GCC. The trained neural model improves on PHAT and SCOT, but CC remains the strongest method in this simulation. A stereo-WAV command-line application and a saved model make inference directly runnable. These results establish software functionality and synthetic performance, not field accuracy or deployed hardware performance.')
p('<b>Evidence scope:</b> Every numeric result in this report comes from the current run saved in results/submission. Historical reports in the repository concern different experiments and are not merged with these results.')
page();h('1. Introduction')
p('Locating a leak can help a maintenance team narrow the segment to inspect. Acoustic correlation compares recordings from sensors on opposite sides of a suspected leak. Propagation through plastic pipes can make leak signals narrow-band and weaken their correlation [1, 2]. This project studies the estimation stage after a leak is suspected.')
sub('Problem, objectives and scope')
p('The input is a synchronized pair of acoustic waveforms, the distance D between sensors and an assumed or calibrated propagation speed c. The output is distance from sensor 1 along the pipe. Objectives are to simulate plausible pipe signals, recover their arrival-time difference, compare classical and neural estimators, quantify errors and demonstrate file-based inference.')
p('The implemented scope is one stationary source between two sensors on a simplified one-dimensional pipe. It does not classify leak versus no-leak, identify multiple simultaneous leaks, solve a complete network, or control physical sensors. A position estimate alone is not evidence that a leak is present.')
h('2. Methodology')
sub('Geometry and sign convention')
p('Sensor 1 sits at x = 0 and sensor 2 at x = D. For leak position x, arrival times are t1 = x/c and t2 = (D - x)/c. Therefore tau = t2 - t1 = (D - 2x)/c and x = (D - c tau)/2. A positive delay means the leak lies closer to sensor 1. The search obeys |tau| &lt;= D/c and reported positions are clipped to [0, D].')
sub('Signal model')
p('The simulator generates a broadband random source and propagates it along direct and first-order reflected paths. A path of length L has a delay L/c, an amplitude factor from transmission or reflection, and attenuation exp(-beta 2 pi f L/c). This is a simplified modelling assumption informed by pipe-acoustic correlation models [2], not a calibrated digital copy of a physical network.')
table([['Setting','Value'],['Sampling / window','8,000 Hz / 4,096 samples (0.512 s)'],['Analysis band','100-2,000 Hz'],['Spacing / source position','10-60 m / 5-95% of sensor spacing'],['Materials','PVC, PE, cast iron, ductile iron, steel'],['Noise and SNR','Independent white or pink noise, -10 to +20 dB'],['Perturbations','Reflections, wall-property variation, gain mismatch and clock offset']],[55,113])
page();h('2. Methodology (continued)')
sub('Classical GCC baselines')
p('A Hann taper precedes a fourth-order causal Butterworth band-pass filter. Generalized cross-correlation uses inverse FFT of W(f) conj(X1(f)) X2(f) [1]. CC uses W = 1, PHAT divides by cross-spectrum magnitude, and SCOT divides by the square root of smoothed channel power spectra. All methods restrict the weighted spectrum to the analysis band. Parabolic interpolation around the peak estimates sub-sample delay.')
sub('Deep-GCC')
p('The existing model combines a shared per-channel convolutional encoder, learned spectral masks and a convolutional lag-map refiner. Classical and coherence-weighted correlation maps provide a useful initialized prior. A physical mask limits candidate delays. Training uses a local/global soft readout and evaluation uses a parabolic peak readout. Shared neural filtering follows the motivation of shift-equivariant GCC methods [3], but this implementation is a project-specific model, not an exact reproduction of that paper.')
p(f'The implemented network has {S["parameter_count"]:,} learned parameters. Parameter count is not a measured MCU memory footprint: runtime buffers, FFT storage, code and quantization overhead would also be needed. The delivered checkpoint contains floating-point weights.')
sub('Training and evaluation protocol')
p('Seed 42 produces separate scenario streams for train, validation and test. Training uses 1,500 pairs, validation 300 and testing 600. Six epochs use AdamW, batch size 64, learning rate 0.003 and gradient clipping. Channel swapping negates the target delay. Coherence/interference and gain augmentations apply to training only. No real-data fine-tuning occurs in this run.')
p(f'The validation criterion is 0.35 times p90 error plus 1.5 times median error. It selects epoch {S["best_epoch"]} among initialization and the six trained epochs. The test set is evaluated only after selection. No settings are changed in response to its metrics. All methods use the same test pairs and calibrated simulator wave speed. This access to true c is an optimistic assumption; a second calculation uses nominal material speed.')
fig('training.png','Figure 1. Recorded training loss and validation selection score. The best checkpoint can precede the final epoch.',130)
page();h('3. Implementation / Simulation')
p('The Python package separates physics, preprocessing, simulation, estimators and evaluation. The submission runner generates all three splits, trains a model, saves the selected checkpoint, evaluates the same held-out pairs with every method, and writes per-scenario CSV predictions, a JSON summary and figures.')
table([['Step','Implementation'],['1. Simulate','scripts/generate_synthetic.py and leakloc.sim.simulator'],['2. Train and select','leakloc.models.train with use_real=false'],['3. Benchmark','scripts/run_submission.py and leakloc.eval.runner'],['4. Apply to audio','scripts/localize_wav.py, stereo PCM WAV at 8 kHz'],['5. Build report','scripts/build_report.py, reads saved numeric evidence']],[40,128])
sub('Core localization code')
story.append(Preformatted('model = GCCBaseline(fs=8000, weighting="cc")\ntau = model.tdoa(pair, max_tau=spacing / speed)\nx_hat = np.clip((spacing - speed * tau) / 2, 0, spacing)',styles['Code2']))
sub('Reproduction commands (Python 3.13)')
story.append(Preformatted('python -m venv .venv\n.venv/Scripts/python -m pip install -r requirements-submission.txt\n.venv/Scripts/python -m pip install -e .\n.venv/Scripts/python -m pytest -q\n.venv/Scripts/python scripts/run_submission.py\n.venv/Scripts/python scripts/build_report.py',styles['Code2']))
p('On Linux/macOS, replace .venv/Scripts/python with .venv/bin/python. CPU PyTorch wheels are pinned for the tested environment. Installation needs internet access; the synthetic experiment and inference need no network connection afterwards. The archive includes the selected checkpoint, a sample stereo WAV and its exact geometry metadata, so an inference demonstration does not require retraining.')
p('Corrections made for this submission include explicit errors for missing real background noise, a true zero-width GCC search, input checks for WAV geometry and format, declared package dependencies, and an offline training path. The original real-data workflow remains available when the separately downloaded dataset is present.')
page();h('4. Results and Discussion')
p('Table 1 compares 600 held-out scenarios with calibrated wave speed. Errors are absolute distances in metres. The within-1-m rate counts errors at most 1 m. The mean and 90th percentile expose occasional large failures that a median can hide.')
table([['Method','Median (m)','p90 (m)','Mean (m)','Within 1 m']]+[[k.upper(),f'{v["median_m"]:.4f}',f'{v["p90_m"]:.3f}',f'{v["mean_m"]:.3f}',f'{v["within_1m"]:.1%}'] for k,v in M.items()],[36,33,33,33,33])
fig('error_cdf.png','Figure 2. Empirical error CDF from all test predictions. The displayed horizontal range ends at 15 m; the table includes all errors.')
p('CC is the best method in this experiment by median, p90, mean and within-1-m rate. Deep-GCC reduces the large-error tail relative to PHAT and SCOT, but the simpler CC baseline is stronger and faster. This outcome supports retaining CC as the default demonstration method. It does not support a claim that a neural model is always more accurate.')
p(f'The best checkpoint comes from epoch {S["best_epoch"]}; continued training lowers the training loss without improving the selected validation criterion. This is consistent with limited generalization under the current data and objective, and motivates further validation rather than reporting the last epoch as the best model.')
page();h('4. Results and Discussion (continued)')
fig('error_by_snr.png','Figure 3. Median error by 5 dB SNR bin. These are groups of different random scenarios, not a paired controlled SNR sweep.',135)
sub('Wave-speed uncertainty')
table([['Method','Median with true c (m)','Median with nominal c (m)']]+[[k.upper(),f'{M[k]["median_m"]:.4f}',f'{v["median_m"]:.4f}'] for k,v in S['nominal_wave_speed_metrics'].items()],[40,64,64])
p('For fixed tau, a wave-speed error delta c changes the position by -tau delta c/2. Small timing errors in ideal simulation therefore do not imply the same distance accuracy on a pipe with uncertain material properties. The nominal-speed calculation retains the original true-speed lag bound and isolates the position-conversion effect; it is not a full unknown-speed benchmark.')
sub('Real-time application and measured compute cost')
table([['Method','Median time (ms)','95th percentile (ms)']]+[[k.upper(),f'{v["median_ms"]:.3f}',f'{v["p95_ms"]:.3f}'] for k,v in S['latency'].items()],[56,56,56])
p('Latency is a CPU microbenchmark of one fixed window, with five warm-up calls and 50 timed repetitions. It includes estimator preprocessing and inference, but excludes audio acquisition, file I/O and network transport. The window lasts 512 ms and a 50% overlap gives a 256 ms update interval. Compute time below this interval makes streaming plausible on this PC; it is not a measured end-to-end live system or MCU deployment.')
page();h('5. Conclusion')
p('The software now provides a complete synthetic experiment and an audio-file localization demonstration. Separate data splits, validation-based checkpoint selection and preserved per-scenario predictions make the reported comparison auditable. CC remains the preferred baseline for this simulation, while Deep-GCC demonstrates a functioning trainable approach that outperforms PHAT and SCOT on the reported measures.')
sub('Limitations and potential improvements')
p('The simulator assumes one stationary source and simplified first-order propagation. Only one random seed and one synthetic distribution were evaluated, so the metrics are descriptive and have no cross-run uncertainty estimate. The model cannot decide whether a leak exists. An independent detector or operator confirmation is required before using its location estimate.')
p('The original repository contains historical analyses of the Aghashahi dataset [4, 5]. The downloaded raw recordings were absent in this environment, so this submission does not revalidate those analyses or present their numbers as newly measured findings. The dataset describes a laboratory testbed, and the original project assumes a midpoint label for its hydrophone configuration. A zero-delay estimator can appear accurate under that assumption, making no-leak controls and independently measured positions essential.')
p('Next steps are to collect recordings with measured positions and calibrated wave speed, validate across independent recording sessions and pipe materials, evaluate leak-presence rejection, repeat across seeds, and test quantized inference on a target device. Hardware acquisition, deployment and a field accuracy guarantee remain outside the delivered software demonstration.')
sub('Project progress at submission')
table([['Completed','Remaining validation'],['Python simulation and signal processing','Measurements on independent physical pipes'],['Classical and neural estimation','Calibrated field positions and uncertainty'],['Training, checkpoint and WAV demonstration','Live acquisition and leak-presence rejection'],['Measured comparisons, report and presentation','Device deployment and energy measurement']],[84,84])
p('<b>Submission evidence:</b> results/submission/summary.json records versions, configuration, parameter count and checkpoint hash. test_predictions.csv provides every method result. history.csv records training and validation. example_metadata.json records the geometry of example_pair.wav. Source code, a portable report and the presentation accompany this submission.')
page();h('6. References')
refs=[
('[1] C. H. Knapp and G. C. Carter (1976). The generalized correlation method for estimation of time delay. IEEE Transactions on Acoustics, Speech, and Signal Processing, 24(4), 320-327.','https://doi.org/10.1109/TASSP.1976.1162830'),
('[2] Y. Gao, M. J. Brennan, P. F. Joseph, J. M. Muggleton and O. Hunaidi (2004). A model of the correlation function of leak noise in buried plastic pipes. Journal of Sound and Vibration, 277(1-2), 133-148.','https://doi.org/10.1016/j.jsv.2003.08.045'),
('[3] A. Berg, M. O\'Connor, K. Astrom and M. Oskarsson (2022). Extending GCC-PHAT using Shift Equivariant Neural Networks. Interspeech 2022, 1791-1795.','https://arxiv.org/abs/2208.04654'),
('[4] M. Aghashahi, L. Sela and M. K. Banks (2023). Benchmarking dataset for leak detection and localization in water distribution systems. Data in Brief, 48, 109148.','https://doi.org/10.1016/j.dib.2023.109148'),
('[5] M. Aghashahi, L. Sela and M. K. Banks (2022). Dataset of Leak Simulations in Experimental Testbed Water Distribution System. Mendeley Data, version 1, CC BY 4.0.','https://data.mendeley.com/datasets/tbrnp6vrnj/1'),
('[6] Project source code, leak-localization. Starting revision: 0fa5c35. Current submission adds reproducible offline execution and reports its own results.','https://github.com/alydinus/leak-localization')]
for text,url in refs:
    p(escape(text)); p(f'<link href="{url}" color="#127D79">{url}</link>')
p('External references checked on 8 December 2026. Figures and numerical tables in this report are original outputs of the supplied Python experiment. No external image assets are used.')
sub('Reproducibility record')
p('Python '+S['python']+'; '+escape(S['platform']))
p('; '.join(f'{k} {v}' for k,v in S['versions'].items()))
p('Checkpoint SHA-256:')
story.append(Preformatted(S['checkpoint_sha256'][:32]+'\n'+S['checkpoint_sha256'][32:],styles['Code2']))
def footer(c,doc):
    c.setStrokeColor(colors.HexColor('#CCE0E5'));c.line(20*mm,18*mm,190*mm,18*mm)
    c.setFont('Helvetica',8);c.setFillColor(colors.HexColor('#465965'))
    c.drawString(20*mm,13*mm,'Alykulov Alydin | COMSE-23 | AI | 8 December 2026')
    c.drawRightString(190*mm,13*mm,str(doc.page))
SimpleDocTemplate(str(OUT/'Leak_Localization_Report.pdf'),pagesize=(210*mm,297*mm),leftMargin=20*mm,rightMargin=20*mm,topMargin=18*mm,bottomMargin=24*mm,title='Leak localization with hydrophone pairs',author='Alykulov Alydin').build(story,onFirstPage=footer,onLaterPages=footer)
print(OUT/'Leak_Localization_Report.pdf')
