# Factorial feature-group ablation for GCN lateral-movement detection

Self-contained harness (NumPy, PyTorch, scikit-learn, SciPy; CPU only) used for the ten-seed factorial ablation
(Appendix C, Tables C3-C4) of the manuscript on graph-based lateral-movement detection from NetFlow telemetry.

- `lm_ablation.py` - synthetic topology-A testbed generator, Table 4/5 features, two-layer GCN and MLP edge-head models, eight variants, paired Wilcoxon tests.
- `results.json`, `lm-gcn-ablation-r2.log` - output of the Kaggle CPU run (seeds 100-109).

Run: `python lm_ablation.py 10 40 results.json` (seeds, max epochs, output file; about 100 s per seed on two CPU cores).

This is a compact re-implementation; absolute values are not comparable with the main ten-seed tables of the manuscript.
