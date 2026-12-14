# Candidate Ataxia Genes (machine learning): data dictionary

**Built:** 9 Dec 2026 · Unit: one row per human protein-coding gene (HGNC, 19,299 genes)
**Author:** Rodolfo B. · **Research use only, not medical advice.**

## Files
| File | Rows | What it contains |
|---|---|---|
| `ataxia_genes_features.csv` | 19,299 | One row per gene: labels (2022 and 2026) and gene features (expression, constraint). |
| `protein_interactions.csv` | 1,089,059 | Human protein-protein pairs, with the date the pair was first recorded (used to keep only pre-2022 pairs in the time split). |
| `gene_ontology_annotations.csv` | 289,748 | Gene Ontology functions of each gene. |
| `ataxia_gene_candidate_scores.csv` | 19,299 | Output of the notebook: model scores for every gene (2026 knowledge). |
| `candidate_literature_check.csv` | 70 | PubMed check of the 70 top candidates (30 list A + 40 list B). |

## Labels (from HPO)
| Column | Meaning |
|---|---|
| `ataxia_gene_2022` / `ataxia_gene_2026` | 1 = gene linked in HPO (release Feb 2022 / Sep 2026) to a disease that has ataxia (HP:0001251 or any child term) as a feature, or whose name contains ataxia / spinocerebellar / cerebellar. **Main label.** |
| `ataxia_named_disease_2022` / `_2026` | 1 = gene of a disease whose **name** contains ataxia / spinocerebellar / cerebellar (stricter). |
| `any_disease_2022` / `_2026` | 1 = gene linked to any disease in HPO. |
| `neuro_disease_2022` / `_2026` | 1 = gene of a disease with a nervous-system feature (HP:0000707), not counting ataxia or cerebellum terms. |

Counts: ataxia genes 969 (2022) → 1,141 (2026); **215 new** between releases (89 had no known disease in 2022). Stricter label: 198 → 214.

## Gene features (`ataxia_genes_features.csv`)
| Column | Meaning |
|---|---|
| `ncbi_gene_id`, `gene`, `ensembl_gene_id`, `gene_name`, `chromosome_band` | Identifiers (HGNC) |
| `expr_cerebellum_log2tpm` | Mean activity in cerebellum + cerebellar hemisphere, log2(TPM+1), GTEx v8 median |
| `expr_brain_other_log2tpm` | Mean activity in the other 11 brain regions |
| `expr_spinal_cord_log2tpm` | Activity in cervical spinal cord |
| `expr_non_brain_log2tpm` | Mean activity in the 41 non-brain tissues |
| `expr_max_log2tpm` | Highest activity in any tissue |
| `cerebellum_specificity` | cerebellum minus non-brain (log2) |
| `brain_specificity` | all brain minus non-brain (log2) |
| `tissue_specificity_tau` | 0 = active everywhere, 1 = only in one tissue |
| `loeuf` | gnomAD v4.1 loss-of-function observed/expected upper bound (MANE transcript). Low = gene does not tolerate loss |
| `pli` | gnomAD probability of loss-of-function intolerance |
| `missense_z` | gnomAD missense constraint Z score (high = intolerant) |

Empty cell = not available (e.g. gene not in GTEx or gnomAD).

## Features computed in the notebook
`ppi_degree`, `ppi_n_ataxia_neighbors`, `ppi_frac_ataxia_neighbors`, `ppi2_frac_ataxia` (partners of partners), `go_n_terms`, `go_max_ataxia_enrichment`, `go_mean_ataxia_enrichment` (log2 enrichment of ataxia genes in the gene's GO terms, leaving the gene itself out), `known_disease_gene`, `known_neuro_disease_gene`. In cross-validation they are recomputed with the test genes' labels hidden.

## protein_interactions.csv
| Column | Meaning |
|---|---|
| `ncbi_gene_id_a`, `ncbi_gene_id_b` | The two genes (a < b) |
| `first_recorded` | Earliest "last modified" date of any record of this pair in NCBI GeneRIF interactions |
| `n_records` | Number of records (sources/papers) |

## gene_ontology_annotations.csv
`ncbi_gene_id`, `go_id`, `go_term` (NCBI gene2go, downloaded Dec 2026; all evidence codes).

## ataxia_gene_candidate_scores.csv
| Column | Meaning |
|---|---|
| `score_logistic_regression`, `score_random_forest`, `score_lightgbm` | Probability-like score from each model (full model, 2026 labels) |
| `consensus_percentile` | Mean percentile of the 3 models (1 = top). Used for **list A** |
| `biology_only_percentile` | Same, for models without the disease flags. Used for **list B** |
| `ataxia_gene_2026`, `any_disease_2026`, `neuro_disease_2026` | Labels (see above) |
| others | Key features repeated for convenience |

## candidate_literature_check.csv
`gene`, `pubmed_hits` (PubMed title/abstract: gene AND (ataxia OR ataxic OR cerebellar), 9 Dec 2026), `literature_category` (supporting / indirect / unclear / none_found), `note`, `example_pmids`. Quick screen of titles, not a systematic review.

## Sources and licenses
HPO (free use with citation; hpo.jax.org) · HGNC (CC0) · GTEx v8 open-access (cite GTEx Consortium 2020) · gnomAD v4.1 (open, cite Chen et al. 2024) · NCBI Gene / GeneRIF interactions (public; underlying BioGRID, HPRD, BIND) · Gene Ontology (CC BY 4.0). This compilation: **CC BY 4.0**.
