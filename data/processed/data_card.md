# Data card: hydrophone recordings

Source: Aghashahi, Sela & Banks (2023), *Benchmarking dataset for leak detection and
localization in water distribution systems*, Data in Brief 48:109148;
Mendeley Data DOI 10.17632/tbrnp6vrnj.1 (file `Hydrophone.zip`, SHA-256
`d070b62306e1146072bc6929c64203af95e2a1df21a52ce6d93fe1a75395a38d`).

| Field | Value |
|---|---|
| Testbed | 47 m of 152.4 mm schedule-80 PVC, looped (LO) or branched (BR) |
| Sensors | 2 hydrophones (H1, H2) at two hydrants, symmetric about the leak |
| Format | headerless little-endian int32 PCM, 8 kHz, mono per file |
| Pairs | 60 (48 leak, 12 no-leak) |
| Duration per pair | 34.9-61.3 s |
| Pairs with unequal H1/H2 length (excluded) | BR_GL_ND_N |
| Background-noise recordings | 2 (saw and traffic, no flow) |
| Window / hop | 4096 / 2048 samples |

Leak types: CC = circumferential crack, LC = longitudinal crack, GL = gasket leak, OL = orifice leak, NL = no leak.
Demand: 0.18 / 0.47 L/s, ND = none, Transient = 0.47 L/s cut to 0 at ~20 s.
Background: N = construction/traffic noise played, NN = none.

## Labels and their limits

The dataset gives no sensor-to-leak distances. The paper states the hydrophones are
symmetric about the leak, so the ground-truth TDOA is taken as 0 and the true leak
position as the midpoint. Every leak recording therefore has the same label; the
real data can test whether an estimator finds the zero-lag arrival, but cannot test
localization at other positions. That is the reason for the simulator (Week 3).

## Split (by topology x leak-type group, never by window)

| Split | Groups | Pairs | Leak pairs | Windows |
|---|---|---|---|---|
| train | BR_CC, BR_GL, LO_LC, LO_OL, BR_NL | 29 | 23 | 4436 |
| val | BR_LC, LO_CC | 12 | 12 | 1779 |
| test | BR_OL, LO_GL, LO_NL | 18 | 12 | 2581 |

Background-noise lengths: 39.8 s, 39.8 s.
