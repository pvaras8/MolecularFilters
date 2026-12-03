# MolecularFilters

Standalone, configuration-driven molecular filtering extracted from the preserved Google Colab notebook. It reads one CSV, applies the notebook protocol in the same order, and writes accepted molecules, rejected molecules with reasons, and a stage summary.

## Installation

The model artifacts were produced with Chemprop v2 APIs and an XGBoost/scikit-learn joblib pipeline. Create the pinned environment without changing any other project environment:

```bash
conda env create -f environment.yml
conda activate molecular_filters
pytest -q
```

The pins in `environment.yml` define the supported reproducible environment. Model deserialization and reference-prediction equivalence should be rechecked whenever any of Chemprop, PyTorch, RDKit, XGBoost, or scikit-learn is changed.

The checkpoint records Lightning 2.6.5 and the joblib scaler records scikit-learn 1.6.1; those exact versions are pinned. The XGBoost artifact loads and predicts with the pinned 2.1.3, although XGBoost emits its generic warning recommending conversion from Python pickle to its stable model format. The supplied artifact is retained unchanged as required.

## Run

```bash
conda activate molecular_filters

python run_filters.py \
  --input-csv input_csvs/molecules.csv \
  --output-csv output_csvs/filtered_molecules.csv
```

Paths in the bundled configuration resolve from the repository, independent of the current working directory. Relative model paths in a custom configuration first resolve beside that configuration. `device` accepts `auto`, `cpu`, or `gpu`; GPU mode requires a CUDA-capable PyTorch installation.

Input and output paths are not restricted to these convenience directories. Both options accept relative or absolute paths, including files and output directories outside this repository. A custom configuration remains available through `--config my_config.yaml`. The output directory is created automatically when it does not exist.

The command never overwrites its input and returns a non-zero status on errors. If an enabled model or dependency is unavailable, execution fails explicitly.

## Input and output

Input must contain `SMILES`. `molecule_id`, `Docking`, and all other columns are optional:

```csv
molecule_id,SMILES,Docking,project
mol-1,CC(=O)Oc1ccccc1C(=O)O,-7.2,example
mol-2,CCO,,example
```

Existing identifiers and metadata are retained. Missing or null identifiers become deterministic `MF-…` values derived from the submitted SMILES. Missing docking values remain `NaN` and pass the optional docking criterion. The accepted output retains `SMILES`, `molecule_id`, metadata, calculated properties, toxicity probabilities, and chemist predictions. Two companion files are generated beside it:

- `<name>_rejected.csv`: rejected input rows and their first sequential rejection stage/reason.
- `<name>_summary.csv`: input, retained, and removed counts for every stage.

Invalid SMILES and canonical duplicates are rejected. For duplicates, the row with the most favorable (most negative) docking score is retained; when docking is absent or tied, input order is stable.

## Default scientific protocol

Stages follow the notebook order:

1. RDKit validation and isomeric canonical SMILES.
2. Removal of the notebook's artificial docking sentinel (`-6.0`) when docking is enabled.
3. Canonical-structure deduplication, keeping best docking.
4. Optional docking ≤ `-6.0` (missing values pass).
5. RDKit LogP `1.5–4.0` inclusive.
6. QED ≥ `0.50`.
7. RDKit SA score ≤ `4.0`.
8. MW ≤ `500`, HBD ≤ `5`, HBA ≤ `10`, rotatable bonds ≤ `10`, TPSA ≤ `140`.
9. Supplied Chemprop checkpoint: every one of 12 Tox21 probabilities strictly below `0.50`.
10. Supplied chemist XGBoost model: ECFP4/2048 plus exported Expert V2 features, probability ≥ `0.50`.

Every filter can be independently disabled in YAML. The bundled defaults intentionally preserve the notebook's unusual behavior in which an exact docking value of `-6.0` is treated as an artificial sentinel before applying the inclusive docking threshold.

## Repository layout

```text
run_filters.py                  CLI and file writing
config.yaml                    notebook-equivalent defaults
environment.yml               pinned Conda environment
filters/                       properties, Chemprop, chemist, and workflow modules
input_csvs/                    local input CSVs (contents ignored by Git)
models/                        supplied trained artifacts (not retrained)
notebooks/                     original notebook, unchanged
output_csvs/                   local filtering results (contents ignored by Git)
tests/                         unit, model-load, threshold, and CSV workflow tests
```

## Scientific provenance and limitations

The original notebook is preserved under `notebooks/` and remains the source of truth. This implementation deliberately removes Colab setup, downloads, training fallbacks, wildcard CSV pooling, interactive display, and browser downloads. It handles one explicit input CSV as requested and does not connect to external repositories.

The original notebook reported 2,834 accepted molecules from its unavailable 8,000-row `inference_8ppr.csv`, but that source CSV is not included here. Therefore full row-for-row equivalence against that run cannot yet be claimed. The tests verify calculations, stage behavior, model input feature order, loading, and small CSV execution; a reference regression test should be added when the original input or a frozen reference set is supplied.

Joblib files must only be loaded from trusted sources. The included model is treated as trusted because it was supplied with this repository.
