# Data acquisition

The study uses `txt_v3.zip` from the SymbTr v3.0 record on Zenodo. The archive contains 3,000 TXT scores. It is not distributed with this repository.

## Workspace

The dataset and all generated files are stored in a workspace outside the repository. The default is `Turkish-Makam-Network-Science-workspace` next to the repository. Set the environment variable `MAKAM_WORKSPACE` to use another directory. The scripts stop if the workspace lies inside the repository.

## Method A: download with the script

```bash
python scripts/s00_download_data.py
```

The script downloads the archive from Zenodo, compares its MD5 and SHA-256 checksums with the expected values and extracts it. It also saves the public metadata of the record. An archive that is already present is not downloaded again.

## Method B: use an archive you already have

```bash
python scripts/s00_download_data.py --archive path/to/txt_v3.zip
```

The archive can be anywhere on your computer. It is verified, copied to the workspace and extracted. This method does not use the network.

## Expected result

```text
<workspace>/data/raw/txt_v3.zip                     MD5 4cfbe8de2bc9a1ee5f203bc283bdc988
<workspace>/data/raw/txt_v3/txt_v3/*.txt            3,000 files
<workspace>/data/raw/zenodo_record_15470412.json    Method A only
```

`run_core.py` begins with an offline check of these files and never downloads anything. The check compares the content of every extracted score with the verified archive and looks for additional files in `data/raw/txt_v3/`. Missing scores are extracted again. If a score was changed or an additional file is present, the script stops before writing anything and names the files. It never overwrites, deletes or repairs existing files.

## Troubleshooting

| Message | Solution |
|---|---|
| `txt_v3.zip not found` | Use Method A or B. Check that `MAKAM_WORKSPACE` has the same value as before. |
| `MD5 mismatch` or `SHA-256 mismatch` | The archive is incomplete or from another release. Remove it and obtain it again. |
| `existing file(s) ... differ from the archive` | An extracted score was changed. Move the file, or all of `data/raw/txt_v3/`, elsewhere and run the script again. |
| `unexpected file(s) not in the archive` | Move the additional files out of `data/raw/txt_v3/`. |
| `Unsafe path in archive` | The archive would write outside the data directory and is rejected. |
| `Download failed` | Check the connection or use Method B. |

## Licence statements

SymbTr is available from two sources that state different licences (checked on 29 December 2026):

| Source | Version described | Stated licence |
|---|---|---|
| [Zenodo record 15470412](https://zenodo.org/records/15470412), used in this study | 3.0 (3,000 pieces) | Creative Commons Attribution 4.0 International |
| [MTG/SymbTr on GitHub](https://github.com/MTG/SymbTr) ([licence file](https://github.com/MTG/SymbTr/blob/master/LICENSE)) | latest release 2.4.3 | Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International |

The two distributions should not be assumed to contain the same files, and neither statement is treated here as overriding the other. The MIT License of this repository applies to neither. Consult the provider if you plan to redistribute scores or data derived from them.

The provider asks users to cite Karaosmanoğlu (2012); see the [README](../README.md#how-to-cite).
