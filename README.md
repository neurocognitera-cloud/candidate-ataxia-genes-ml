# Finding new candidate ataxia genes with machine learning

**Author:** Rodolfo B. · Research study · **Not for clinical use**

More than a thousand human genes are already linked to diseases that cause ataxia, and new ones are found every year. This project asks a simple question: **which genes, not yet linked to ataxia, look most like the known ataxia genes?** It describes **all 19,299 human protein-coding genes** with public data and uses simple, explainable machine learning to rank candidate genes for further research.

> ⚠️ **Important: research use only**
>
> - **Not medical advice.** Do not use these scores for diagnosis, genetic testing decisions or genetic counselling. People with ataxia should talk to their neurologist or geneticist.
> - **Not expert-reviewed.** The candidate lists have **not** been reviewed by clinical specialists. A high score is a **hypothesis for research**, not evidence that a gene causes ataxia.
> - **Known limits.** The label includes genes where ataxia is a minor sign of a wider syndrome. Well-studied genes are favoured. Some 2026 gene-function data may leak into the 2022 test.
> - **No personal data.** All data are public, gene-level records; no individual patient information is included.
> - **Feedback welcome.** Neurologists, geneticists and data scientists: please open an issue to help validate or correct this work.

## Links

- 📊 **Dataset (Kaggle):** [Candidate ataxia genes: ML on 19,299 human genes](https://www.kaggle.com/datasets/neurocogniterahealth/candidate-ataxia-genes-ml-on-19299-human-genes)
- 📓 **Analysis notebook (Kaggle, runs in the browser):** [Finding new candidate ataxia genes with ML](https://www.kaggle.com/code/neurocogniterahealth/finding-new-candidate-ataxia-genes-with-ml)
- 🛠️ **Dataset-building notebook (Kaggle):** [Build candidate ataxia genes dataset](https://www.kaggle.com/code/neurocogniterahealth/build-candidate-ataxia-genes-dataset)

The large data files (about 45 MB) are kept on Kaggle and are not stored in this repository.

## What the study does

1. For each gene, collects public clues: how active it is in the **cerebellum** and brain (GTEx), how well it **tolerates damaging changes** in healthy people (gnomAD), which **proteins it interacts with** (NCBI Gene), and its known **functions** (Gene Ontology).
2. Marks which genes were linked to ataxia in the Human Phenotype Ontology (HPO) in **February 2022** (969 genes) and in **September 2026** (1,141 genes).
3. Trains three models (logistic regression, random forest, LightGBM) to recognise genes that resemble the known ataxia genes.
4. **Honest test (time split):** trains only on what was known in February 2022 and checks whether the model already ranked highly the **215 genes linked to ataxia later** (2022 to 2026).
5. Ranks all remaining genes and checks the top 70 candidates against PubMed.

## Results, stated honestly

- In the time-split test, the model's **top 100 contained 12 of the 215 genes** linked to ataxia later: about **10 times more than chance** (ROC AUC 0.79; 0.5 would be a coin toss).
- For genes with **no known disease at all**, a biology-only model was 5 to 7 times better than chance in its top 100 (ROC AUC about 0.73), but the numbers are small (3 to 4 genes out of 89).
- Cross-validation gives ROC AUC about 0.96, but this is optimistic; the time-split result above is the fairer one.
- The strongest single clue is that a gene is already linked to some nervous-system disease.

**Candidates.** List A (30 genes) are already linked to a disease, but ataxia is not yet recorded for it. List B (40 genes) have no known disease. A quick PubMed check of these 70 genes found 5 with supporting evidence, 11 indirect, 22 unclear and 32 with no paper at all. Examples from list B: **MAP1A** (Purkinje cell loss in mutant mice), **ABCD2** (late-onset ataxia in knockout mice), **KCNC4** (close relative of the SCA13 gene KCNC3).

## Repository contents

| Path | What it is |
|---|---|
| `notebook/ataxia_new_genes.ipynb` | Full analysis with outputs (same analysis as the Kaggle notebook) |
| `scripts/` | Scripts used to build the data and run the exploratory analysis: `s0_check_label_counts.py` (label counts), `s1_build_gene_table.py` (gene table), `s2_models_exploratory.py` (models), `s3_build_kaggle_dataset.py` (dataset files), `s4_literature_check.py` (PubMed check), `s5_build_notebook.py` (builds the notebook) |
| `results/` | Model performance (exploratory run) and the 70 top candidates with the literature check |
| `docs/data_dictionary.md` | Description of all files and columns |

Note: the scripts use local folder paths from the original work environment; adjust them before running. The exploratory scripts may give numbers that differ slightly from the final notebook.

**To run the notebook:** the easiest way is on Kaggle (links above). Locally, download the CSV files from Kaggle and install `pandas numpy scipy matplotlib scikit-learn lightgbm`.

## Data sources

- **Human Phenotype Ontology (HPO)**, releases of February 2022 and September 2026.
- **HGNC** (list of human protein-coding genes).
- **GTEx v8** (gene activity in tissues).
- **gnomAD v4.1** (tolerance to damaging changes). CC0.
- **NCBI Gene** interactions (from BioGRID, HPRD, BIND) and **Gene Ontology** annotations.
- **PubMed** (literature check, December 2026).

Please cite the original sources when reusing.

## License

Code in this repository is released under the [Apache License 2.0](LICENSE). The derived dataset on Kaggle is released under **CC BY 4.0**. Original data remain under the licenses of their sources listed above.

## Collaboration

Clinicians, geneticists and data scientists who want to review, correct or extend this work are welcome to open an issue here or comment on Kaggle. Contact: **Rodolfo B.**

See also the earlier study by the same author: [Predicting the pathogenicity of variants in ataxia genes](https://github.com/neurocognitera-cloud/ataxia-variant-pathogenicity).
