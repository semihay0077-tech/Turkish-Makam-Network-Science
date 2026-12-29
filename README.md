# Network-Based Analysis of Melodic Complexity and Structural Diversity in Turkish Makam Music

This repository contains the research code for a network analysis of notated Turkish makam melodies. Each piece is represented as a directed weighted network of pitch transitions, and the networks are compared across musical forms and makams.

**Author:** Semih Ay ([ORCID 0009-0001-7214-3655](https://orcid.org/0009-0001-7214-3655)), Institute for Data Science and Artificial Intelligence, Boğaziçi University

## Research question and contribution

The study asks how the melodic structure of Turkish makam music differs between forms and between makams, and which microtonal representations capture these differences.

1. Do musical forms differ in the network properties of their melodies?
2. How do the 20 best-represented makams differ?
3. Which interval and contour representations best distinguish makams and forms?
4. Do network and musical embeddings recover interpretable similarities?

The main contribution is an adaptation of the melodic network framework of Di Marco et al. (2026), developed for Western music, to a repertoire with finer pitch distinctions. It is combined with microtonal interval representations, null models, and statistical models that account for piece length and for the association between form and makam.

"Complexity" and "diversity" refer to measurable properties of notated transitions, such as network size, density and the evenness of continuations. They do not refer to aesthetic value or perceived complexity.

## Data and pitch representation

The analysis uses the TXT scores of SymbTr v3.0. After the inclusion rules are applied, 2,791 of the 3,000 scores remain. The form comparison uses 11 forms (2,560 pieces) and the makam comparison uses 20 makams (1,967 pieces).

Pitches are the notated 53-TET values of SymbTr (Koma53, 53 steps per octave). Octaves are kept distinct, so the same pitch class in two octaves forms two nodes.

**SymbTr is not included in this repository.** It must be obtained from its provider, as described below.

## Method

- **Networks.** Nodes are the distinct pitches of a piece. An edge weight counts how often one pitch directly follows another. Rests interrupt the sequence, and repetitions of the same pitch are not counted as edges.
- **Measures.** Node count, density, reciprocity, weighted reciprocity, mean node entropy, global efficiency and weighted global efficiency.
- **Null models.** Rewiring that preserves out-degrees, shuffling of outgoing weights, and a Maslov–Sneppen variant for sensitivity analysis.
- **Group comparisons.** Rank-based tests, regression models adjusted for length and for the other grouping factor, stratified permutation tests, balanced subsampling and Holm correction.
- **Representations.** Undirected (R1) and directed (R2) interval vectors and contour descriptors (R3), compared by nested cross-validation.
- **Similarity.** PERMANOVA, dispersion tests, UMAP and graph2vec.

Full definitions are in [docs/methodology.md](docs/methodology.md).

## Repository structure

```text
configs/      analysis configuration
src/          parsing, networks, metrics, null models, representations, statistics
scripts/      analysis stages s00 to s11
tests/        unit, integration, golden (regression) and smoke tests
docs/         methodology, data acquisition, reproducibility
notebooks/    Google Colab notebook
run_core.py   full analysis      generate_figures.py   redraw figures
run_all.py    analysis + tests   run_optional.py       check of optional extensions
run_tests.py  test runner
```

## Installation

Use Python 3.10 and run all commands from the repository root.

Windows (PowerShell):

```powershell
py -3.10 -m venv ..\makam-env
..\makam-env\Scripts\Activate.ps1
python -m pip install -r requirements-lock.txt
```

Linux or macOS:

```bash
python3.10 -m venv ../makam-env
source ../makam-env/bin/activate
python -m pip install -r requirements-lock.txt
```

## Data and output location

The dataset and all generated files are kept in a *workspace* outside the repository. The default is a sibling directory named `Turkish-Makam-Network-Science-workspace`. To choose another location, set `MAKAM_WORKSPACE` before running any command:

```powershell
$env:MAKAM_WORKSPACE = "D:\makam-workspace"
```

```bash
export MAKAM_WORKSPACE="$HOME/makam-workspace"
```

A workspace inside the repository is refused, so that dataset files cannot be committed by accident.

| Directory in the workspace | Content |
|---|---|
| `data/` | SymbTr archive and scores, networks, representations |
| `results/` | Statistical results and checkpoints |
| `tables/`, `figures/`, `logs/` | Tables, figures and run logs |
| `tests/golden/` | Local regression values |

Obtain the dataset once, either with the download script or from an archive that you downloaded yourself:

```bash
python scripts/s00_download_data.py
python scripts/s00_download_data.py --archive path/to/txt_v3.zip
```

Both commands verify the MD5 and SHA-256 checksums of the archive and compare every extracted score with it. No other script uses the network. See [docs/data_acquisition.md](docs/data_acquisition.md).

## Reproducing the analysis

```bash
python run_core.py            # full analysis, tables, figures and output checks
python run_core.py --list     # list the stages
python run_core.py s04 s05    # run only stages whose name contains the given text
python run_all.py             # full analysis, optional check and tests
```

The last stage checks the outputs. If any check fails, these commands stop with a non-zero exit code; the individual results are in `results/core/output_validation_checks.csv`.

Set `MAKAM_WORKERS` to limit the number of parallel processes. An interrupted null-model stage continues from its last checkpoint. To recreate only the tables and figures from existing results:

```bash
python scripts/s09_tables_and_summaries.py
python generate_figures.py
```

`python run_optional.py` reports the status of two extensions that are not implemented: a temporal analysis (SymbTr has no composition dates) and a comparison of traditional seyir categories (no sourced labels were available).

A [Google Colab notebook](notebooks/colab_run.ipynb) contains the same steps.

### Tested environment

The full analysis was run from an empty workspace on Windows 10 with Python 3.10.6. With 8 worker processes on a computer with 16 logical processors and 15 GB of memory, it took 45 minutes and produced about 255 MB of files. No GPU is needed. The full analysis has not been tested on Linux, macOS or Colab. An external review reported that the 52 dataset-independent tests of an earlier revision passed on Linux with Python 3.10.22. See [docs/reproducibility.md](docs/reproducibility.md).

## Tests

```bash
python run_tests.py --independent                 # needs no dataset
python run_tests.py --dataset                     # needs SymbTr and generated outputs
python tests/smoke/run_synthetic_pipeline.py      # all stages on artificial scores
```

The **smoke test** and the **full run** serve different purposes. The smoke test uses randomly generated scores and reduced settings. It shows that the software works, takes about five minutes, and its numbers have no musical meaning. The five output checks that expect the size of SymbTr must fail in this test; any other result is an error. Only `run_core.py` with SymbTr reproduces the results of the study.

The golden tests compare the code with values that it saved earlier on your copy of SymbTr, and therefore detect unintended changes. `python run_core.py s00 s01` creates these values.

## Limitations

- The scores record notation, not performed intonation.
- The TXT files have no phrase boundaries, so transitions may cross a phrase boundary that is not marked by a rest.
- Form, makam, composer and piece length are associated in the corpus. Adjusted and stratified analyses reduce this confounding but do not remove it.
- Some measures depend on piece length and on definitions, especially node entropy and weighted efficiency.
- The null-model code of the reference study was not available, so the null models are approximations of its description.
- R3 describes melodic contour and is not a direct measure of seyir.

## How to cite

If you use this software in your research, please cite it with the metadata in [CITATION.cff](CITATION.cff):

> Ay, S. (2026). *Network-Based Analysis of Melodic Complexity and Structural Diversity in Turkish Makam Music* [Computer software].

Please cite the dataset and the reference study separately where they are relevant to your work.

**Dataset**

- Karaosmanoğlu, M. K. (2016). *Turkish maqam music symbolic data (SymbTr v3.0)* [Data set]. Zenodo. <https://doi.org/10.5281/zenodo.15470412>
- Karaosmanoğlu, M. K. (2012). A Turkish makam music symbolic database for music information retrieval: SymbTr. In *Proceedings of the 13th International Society for Music Information Retrieval Conference (ISMIR)* (pp. 223–228).

**Reference study**

- Di Marco, N., Loru, E., Galeazzi, A., Cinelli, M., & Quattrociocchi, W. (2026). Decoding the evolution of melodic and harmonic structure of Western music through the lens of network science. *Scientific Reports, 16*(1), 11121. <https://doi.org/10.1038/s41598-026-42872-7>

## Licence

Licences apply to individual files:

| Files | Licence |
|---|---|
| Original source code and documentation, except the file below | [MIT License](LICENSE) |
| `src/embeddings/graph2vec.py` | [GNU General Public License v3.0 only](LICENSES/GPL-3.0.txt) (`GPL-3.0-only`) |

The two licences are not alternatives for the whole repository. `graph2vec.py` closely follows the implementation in [karateclub 1.3.3](https://github.com/benedekrozemberczki/karateclub/tree/v_10303) by Benedek Rozemberczki. The licence file and the `license` field of that release state GPL v3, whereas its package classifier states MIT. Because of this inconsistency, the more restrictive statement is followed here.

Files under the MIT License can be reused separately under its terms. The embedding stage (`scripts/s06_embeddings_similarity.py`) imports `graph2vec.py`, so distributing the combined program may require compliance with GPL v3 for the program as a whole. This section describes how the files are licensed and is not legal advice.

The MIT License does not apply to SymbTr or to other third-party material. SymbTr was created by M. Kemal Karaosmanoğlu, and its providers state different licences for different distributions; see [docs/data_acquisition.md](docs/data_acquisition.md#licence-statements). Users are responsible for complying with the terms of the source they use.
