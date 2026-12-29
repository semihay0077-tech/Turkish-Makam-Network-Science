# Reproducibility

## Fixed inputs

- **Data:** the archive is identified by its MD5 and SHA-256 checksums in the configuration, and every extracted score is compared with the archive.
- **Software:** `requirements-lock.txt` pins all packages for Python 3.10.
- **Seeds:** the null models combine base seed 20261205 with a hash of the file identifier, so each piece has its own random stream and the number of workers does not matter. The benchmark uses seed 1234, UMAP seeds 0 to 4, and graph2vec seed 42.

## Reproducing the study

Follow the [README](../README.md): install the pinned environment, obtain SymbTr and run `python run_core.py`. The last stage, `s10_validate_outputs.py`, checks corpus sizes, value ranges, and the agreement of tables, figures and results. Its report is `results/core/output_validation_checks.csv` in the workspace. The report is saved in every case. If a check fails, the script returns exit code 3, and `run_core.py` and `run_all.py` also stop with a non-zero exit code.

## Verification of this repository

In December 2026, the complete analysis was run with this code in a new Python environment and an empty workspace, using the full dataset and all configured settings. The outputs were compared with the author's original results.

| Item | Result |
|---|---|
| Corpus, networks, measures and representations | Identical |
| Null models (100 draws per piece and model) | Identical |
| Statistical tests, effect sizes and sensitivity analyses | Identical |
| Classification splits, predictions and scores | Identical |
| graph2vec vectors, UMAP coordinates and similarity results | Identical |
| Figures and tables | Identical |
| Null-model stability runs | Identical, except that mean node entropy now follows the current definition; the original files preceded that correction |

Both runs were made on the same computer, a Windows 10 system with Python 3.10.6. The comparison therefore shows that the published code reproduces the study, but not that the results are identical on other systems. In particular, UMAP layouts can differ between processors and package versions. Their axes have no direct meaning, and quantitative similarity results are computed in the original feature spaces.

Main running times with 8 worker processes:

| Stage | Minutes |
|---|---|
| Null models (`s03`), main run | 7 |
| Group comparisons (`s04`) | 4 |
| Classification (`s05`), main run | 12 |
| Embeddings and similarity (`s06`) | 3 |
| Null-model stability runs | 5 |
| Classification, sensitivity run | 9 |
| All stages and tests | 45 |

## Interrupted runs

The null-model stage saves its draws in blocks of 100 pieces and continues from the last block after an interruption. Blocks are recognised only by their number and the number of draws. **After changing the data, the inclusion rules, the seed or the network code, delete the `null_chunks*` directories** in `results/core/` and `results/sensitivity/` of the workspace; otherwise old draws are reused.

## Notes

- Some checks in `s10_validate_outputs.py` expect the corpus sizes of SymbTr v3.0 and report FAIL for any other corpus, including the artificial scores of the smoke test. The smoke test accepts exactly these five failures. This exception is part of the test script only; the validation script has no option to ignore a failed check.
- `s02` to `s06` accept a `--pilot` option that writes to `results/pilot/`. For `s02_build_corpus.py`, supply a text file with one file identifier per line.
