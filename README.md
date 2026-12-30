# phenotype-prediction

Linear models that predict the antibiotic response of *Streptococcus pneumoniae* from bulk RNA-seq. Two phenotypes are modeled:

- **Survival:** log<sub>10</sub> CFU after treatment, predicted from gene-level TPM.
- **Synergy:** the excess over Bliss (EOB) score of a drug combination, predicted from gene-level transcriptional interaction scores.

This work was carried out in the van Opijnen Lab at Boston Children's Hospital.

```text
RNA-seq counts ─► TPM (survival)             ─┐
                  log2FC interaction (synergy) ─┴─► scale ─► PLS / ElasticNet ─► nested CV R²
```

## Methods

### Prediction targets

For each treatment, the **surviving fraction** $v$ is the treated CFU divided by the CFU of the no-drug control (NDC) at the same timepoint. For drugs $A$ and $B$ given alone and together, synergy is scored with Bliss independence:

$$
\text{EOB} = v_A \, v_B - v_{AB}
$$

$\text{EOB} > 0$ means the combination kills more cells than expected if the two drugs acted independently. `src/dge_data.py` also implements the highest single agent (HSA) score, $\min(v_A, v_B) - v_{AB}$.

### Features

- **Survival model:** TPM computed from featureCounts output for each gene.
- **Synergy model:** for each gene, the non-additive part of the transcriptional response to the combination,

$$
s = \log_2\text{FC}_{AB} - \log_2\text{FC}_A - \log_2\text{FC}_B,
$$

where each log<sub>2</sub> fold change is measured against the time-matched NDC.

### Models

All models are scikit-learn pipelines: features are standardized, then fit with one of two regressors.

- **PLS regression:** the number of components (3–19) is chosen by an inner 5-fold grid search on MSE.
- **ElasticNet:** `ElasticNetCV` with inner 5-fold CV. Used for synergy only.

Performance is reported as test-set $R^2$ inside a nested cross-validation.

### Validation schemes

| Split | Purpose | Used for |
|---|---|---|
| 5-fold, stratified by drug combination | Baseline within-distribution performance | Survival, synergy |
| Leave-one-combination-out | Generalization to an unseen drug pair | Synergy |
| Leave-one-timepoint-out | Generalization to an unseen exposure time | Synergy |
| Sparse dose matrix | How few combination measurements are needed for training | Survival, synergy |

The sparse-matrix experiments train on all monotherapies plus a subset of the dose–dose combination grid, such as the diagonal (equal doses), the first row or column, or a union of these. The model is then tested on the remaining combinations. A separate experiment tracks how $R^2$ changes as more combination samples are added to the training set.

### External evaluation and interpretation

- **External evaluation:** the final survival model (`models/diagonal_cfu_model.pkl`, trained on monotherapies plus the equal-dose diagonal) is applied to an independent, previously published 1× MIC dataset. Its predictions are compared against OD600 growth curves and transcriptional entropy.
- **Interpretation:** genes are ranked by PLS coefficient, and the ranked list is tested for pathway enrichment with preranked GSEA (`gseapy`) using TIGR4 annotation categories.

## Data

The data is bulk RNA-seq of *S. pneumoniae* TIGR4 treated with cefepime (CEF), ciprofloxacin (CIP), vancomycin (VNC), and rifampicin (RIF). Each drug was given alone and in the pairs CEF+CIP, CIP+VNC, and CEF+RIF, at sub-MIC doses, with sampling at 1, 2, and 4 h. Each sample has matched CFU counts.

The data has not been publicly released and is not included in this repository.

## Quick start

Requires Python 3.11 (CPU only, no GPU needed).


```bash
git clone https://github.com/eddykang06/phenotype-prediction.git
cd phenotype-prediction
conda create -n phenotype-prediction python=3.11 -y
conda activate phenotype-prediction
pip install -r requirements.txt
```

Set `data_dir` in `configs/data_loader.yaml` to the local data directory. The loaders expect this layout:

```text
<data_dir>/
├── fcnts_timezero/          # featureCounts output (survival model)
├── cfus/                    # CFU tables, one CSV per experiment
├── dge/                     # DGE results vs. NDC, one CSV per condition (synergy model)
├── Annotation_TIGR4.tsv     # Gene annotations used for heatmaps and GSEA
└── entropy_data/            # External evaluation dataset
    ├── fcnts/
    ├── od600/growth_curves.csv
    └── entropy/entropy_values.csv
```

## Training

Run the notebooks from the `notebooks/` directory, in order. Each trains with the nested cross-validation in `src/train.py`.

| Notebook | Description |
|---|---|
| `01-eda.ipynb` | DEG counts over time and dose, log<sub>2</sub>FC heatmaps, and distributions of interaction and synergy scores |
| `02-cfu-prediction.ipynb` | Nested CV for the survival model, sparse dose-matrix experiments, and training-set size experiment |
| `05-synergy-prediction.ipynb` | PLS and ElasticNet synergy models under each validation scheme |

## Eval

| Notebook | Description |
|---|---|
| `03-cfu-interpretation.ipynb` | Coefficient ranking and GSEA for the saved survival model |
| `04-cfu-evaluation.ipynb` | Survival model predictions on the external dataset vs. OD600 and entropy |
| `06-synergy-interpretation.ipynb` | Per-combination feature ranking, GSEA, and heatmaps of top genes |

## Layout

```text
phenotype-prediction/
├── configs/
│   └── data_loader.yaml     # Path to the local data directory
├── models/
│   └── diagonal_cfu_model.pkl   # Trained survival model (PLS)
├── notebooks/               # Analysis notebooks (see Training and Eval)
├── src/
│   ├── tpm_data.py          # featureCounts → TPM, CFU loading
│   ├── dge_data.py          # log2FC loading, interaction, EOB, and HSA scores
│   ├── eval_data.py         # External evaluation dataset loading
│   ├── metadata.py          # Parses drugs, doses, and timepoint from condition labels
│   ├── split.py             # Stratified, held-out, and random combination splits
│   ├── train.py             # Nested CV, custom train/test training, data-size experiment
│   ├── interpret.py         # Coefficient ranking and preranked GSEA
│   ├── eval.py              # External evaluation plots
│   └── eda.py               # DEG counts, heatmaps, and annotations
└── requirements.txt
```
