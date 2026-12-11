# Classifying Horizon 2020 project abstracts with EuroSciVoc

We predict one EuroSciVoc research category from the abstract of a Horizon 2020 project. The primary task has 39 level-2 categories. A six-class level-1 control tests how the results change when the target is broader. On the shared level-2 test set, fine-tuned BERT had the highest observed macro-F1 (0.3775), followed by TF-IDF with logistic regression (0.3636). The paired interval for this difference includes zero. At level 1, the corresponding advantage was 0.0735 macro-F1, with a 95% interval of [0.0535, 0.0938].

The extension asks how much of a project’s full category set an abstract classifier can recover. On the same held-out projects, switching from one TF-IDF prediction to independent category classifiers raised multi-label micro-F1 from 0.4679 to 0.6530.

## Data, target and exploratory analysis

The course workbook `projects.xlsx` contains 35,378 CORDIS records for Horizon 2020 projects and 19 columns. We use `summary` as the sole predictor. The other fields include identifiers, titles, dates, funding, countries, publication and patent IDs, and EuroSciVoc codes. The codes appear only in target construction and error analysis. The separate `SciVocCodes.xlsx` workbook maps codes to taxonomy paths. [CORDIS Horizon 2020 data catalogue](https://data.europa.eu/data/datasets/cordish2020projects)

| Data check | Observed value |
|---|---:|
| Original projects | 35,378 |
| Missing summaries in the raw workbook | 0 |
| Missing start dates / end dates | 11 / 11 |
| Missing EuroSciVoc code cells | 3,326 |
| Missing master call / publication IDs / patent IDs | 20,358 / 18,166 / 34,499 |
| Projects with a valid level-2 label | 31,982 (90.40%) |
| Projects without a valid level-2 label | 3,396 (9.60%) |
| Labeled projects removed for a blank abstract | 0 |
| Level-2 / level-1 classes | 39 / 6 |

The code column stores ordered, list-like strings. For each project, we parse the list and check the codes from left to right. We skip unknown or missing paths and paths with only one level. The first path with at least two levels supplies both the level-1 and level-2 names from its first two components, even when the code names a deeper term. A project with no such path is excluded from both experiments. The notebook checks the rule on synthetic examples before modeling.

The observed retention was 90.40%, about 0.09 percentage points above the assignment's approximate 90.31% checkpoint. The workbook audit confirms 3,326 missing code cells and 70 additional exclusions among rows with a code cell. The source of the difference from the handout figure remains unresolved.

| Level-1 category | Projects | Share |
|---|---:|---:|
| Natural sciences | 12,523 | 39.16% |
| Engineering and technology | 6,625 | 20.71% |
| Social sciences | 5,907 | 18.47% |
| Medical and health sciences | 5,134 | 16.05% |
| Humanities | 1,146 | 3.58% |
| Agricultural sciences | 647 | 2.02% |

| Five largest level-2 categories | Projects | Share |
|---|---:|---:|
| Biological sciences | 3,464 | 10.83% |
| Computer and information sciences | 2,912 | 9.11% |
| Physical sciences | 2,613 | 8.17% |
| Environmental engineering | 2,023 | 6.33% |
| Basic medicine | 1,914 | 5.98% |

| Abstract length (words) | Minimum | 25th percentile | Median | 75th percentile | Maximum |
|---|---:|---:|---:|---:|---:|
| Labeled abstracts | 1 | 257 | 276 | 289 | 587 |

The median abstract has 276 whitespace-delimited words. The middle half ranges from 257 to 289 words, and the full range is 1–587. The length, start-year and coordinator-country figures cover the labeled data. The year plot omits 11 unavailable dates. Projects with multiple semicolon-separated coordinator codes contribute once per distinct code.

![Distribution of abstract lengths in words](figures/abstract_length_distribution.png)

![Labeled projects by recorded start year](figures/projects_by_start_year.png)

![Labeled project counts by coordinator country code](figures/coordinator_countries.png)

For exploratory term counts, we used lowercase words of at least three letters from training abstracts, excluding the WordCloud stop-word list. The three most frequent terms are shown below.

| Training term | Occurrences |
|---|---:|
| will | 77,969 |
| project | 26,135 |
| new | 20,268 |

The notebook prints one training excerpt per level-2 category and shows the full field, missingness and class tables. The exploratory term counts use a simpler tokenizer than the modeling pipeline.

![Word cloud built from the training abstracts](figures/training_abstract_word_cloud.png)

## Experimental protocol

| Split | Projects | Share | Level-2 classes represented |
|---|---:|---:|---:|
| Training | 22,390 | 70.01% | 39 |
| Validation | 4,796 | 15.00% | 39 |
| Test | 4,796 | 15.00% | 39 |

Every model uses the [same project-to-split assignment](local_data/split_ids.csv). Abstracts that match after whitespace normalization are kept together. The split procedure groups by normalized text, uses the level-2 label of the lowest project ID as the group's representative class and shuffles groups within each class with seed 42. Groups from a representative class with fewer than three groups are kept in training. Each eligible class contributes at least one group to each held-out split. Projects within a group retain their individual labels.

We fit the TF-IDF vocabulary and IDF, the Word2Vec model and the Word2Vec scaler on training rows. Local hyperparameters and BERT checkpoints are selected using validation macro-F1. Test predictions are produced after selection. Level 1 reuses the same projects and assignments.

Accuracy measures agreement with the reference label across projects. Macro-F1 averages the class-specific F1 scores with equal weight. This gives rare classes the same influence as common classes. The baseline always predicts the most common training category, biological sciences at level 2 and natural sciences at level 1.

## Document representations and models

| Representation | Implementation |
|---|---|
| TF-IDF | spaCy `en_core_web_sm` provides tokenization, English stop-word filtering and lemmatization of alphabetic tokens. The cleaner lowercases tokens, keeps alphanumeric tokens of at least two characters and drops pure numbers. A tokenizer rule preserves contiguous letter–number tokens such as `H2O`. The vectorizer uses unigrams, `min_df=5`, `max_df=0.50`, sublinear term frequency (`1 + log(count)`) and L2 normalization. The fitted vocabulary contains 17,633 terms. |
| Word2Vec | Gensim skip-gram learns 200-dimensional word vectors from the same cleaned training corpus with context window 5, minimum token count 5, 5 epochs, one worker and seed 42. Each abstract is the mean of its known token vectors. Unknown tokens are skipped, with an all-zero vector before scaling when no tokens have vectors. The training vocabulary contains 23,913 terms. The unknown-token rate was 2.74% on training and 3.77% on validation, with zero vectorless abstracts in either split. A training-fitted standard scaler transforms the document means. |
| Frozen BERT | The pretrained `bert-base-uncased` encoder processes the raw abstracts in batches of 8 with dynamic padding and right truncation at 512 positions including special tokens. The 768-dimensional document vector is the mean of the final hidden vectors at content positions. Padding and special tokens are masked. The encoder weights remain fixed. |

| Model | Validation search and fixed settings |
|---|---|
| Logistic regression | scikit-learn `lbfgs`, `C ∈ {0.1, 1, 10}` for each representation and at most 3,000 iterations. |
| PyTorch MLP | One hidden layer with ReLU. Width 64 or 128 per representation. Adam at 0.001, cross-entropy, batch size 128, seed 42 and up to 10 epochs. The weights from the highest validation macro-F1 epoch are restored. |
| Fine-tuned BERT | `bert-base-uncased` with a new classification head. The encoder and head are trained together with Hugging Face Trainer on raw abstracts, using the same 512-position limit. We compared learning rates of 2e-5 and 5e-5 over two epochs, with seed 42, train batches of 8, gradient accumulation over 2 steps, evaluation batches of 16 and mixed precision on Colab GPU. Model selection compares the validation score at each epoch. |

The selected level-2 settings are listed alongside the test results below. The BERT validation curve shows the measurements for both learning rates. At epoch 2, 5e-5 reached 0.3807 macro-F1 versus 0.3182 at 2e-5.

![Accuracy and macro-F1 over the two validation epochs for each BERT learning rate](figures/bert_validation_curves.png)

[Full BERT validation epochs](results_43/bert_validation_epochs.csv) · [Selected level-2 configurations](results_44/l2_selected_configurations.csv)

## Held-out comparison

| Model | Input | Selected level-2 setting | Level-2 validation macro-F1 | Level-2 test accuracy | Level-2 test macro-F1 | Level-1 test accuracy | Level-1 test macro-F1 |
|---|---|---|---:|---:|---:|---:|---:|
| Majority baseline | Training class frequencies | Most frequent class | 0.0050 | 10.84% | 0.0050 | 39.16% | 0.0938 |
| Logistic regression | TF-IDF | C = 10 | 0.3579 | 50.85% | 0.3636 | 66.14% | 0.6124 |
| Logistic regression | Word2Vec | C = 0.1 | 0.3025 | 45.81% | 0.3047 | 65.14% | 0.5844 |
| Logistic regression | Frozen BERT | C = 1 | 0.3106 | 45.89% | 0.3218 | 63.64% | 0.5743 |
| PyTorch MLP | TF-IDF | 128 units, epoch 9 | 0.3498 | 49.23% | 0.3532 | — | — |
| PyTorch MLP | Word2Vec | 128 units, epoch 9 | 0.2988 | 46.73% | 0.2985 | — | — |
| PyTorch MLP | Frozen BERT | 128 units, epoch 7 | 0.2510 | 43.18% | 0.2403 | — | — |
| Fine-tuned BERT | Raw abstracts | 5e-5, epoch 2 | **0.3807** | **58.88%** | **0.3775** | **72.37%** | **0.6860** |

For the level-1 control, we trained a new six-class BERT model from the pretrained checkpoint using the winning level-2 settings. We refit logistic regression with the level-2-selected `C` for each frozen representation on the level-1 training labels. Dashes mark MLP configurations outside the control experiment.

![Level-2 test macro-F1 for the baseline and all model–representation combinations](figures/l2_test_macro_f1.png)

We estimated test-set uncertainty with 3,000 paired bootstrap draws over 4,793 abstract groups. Each draw uses the same resampled groups for both models. We calculate percentile intervals for the difference A − B and consider the sign distinguishable on this test set when its interval excludes zero. The distances from the observed differences to the interval bound toward zero are about 0.016–0.023 macro-F1 points for these comparisons. This quantifies test-sample uncertainty for the fitted models. We used one training seed.

| Level | Comparison (A − B) | Difference in macro-F1 | Paired 95% interval |
|---|---|---:|---:|
| 2 | Fine-tuned BERT − TF-IDF logistic regression | +0.0139 | [−0.0073, +0.0357] |
| 2 | TF-IDF − Word2Vec, both logistic regression | +0.0589 | [+0.0363, +0.0790] |
| 2 | TF-IDF − frozen BERT, both logistic regression | +0.0418 | [+0.0194, +0.0650] |
| 2 | Word2Vec − frozen BERT, both logistic regression | −0.0171 | [−0.0385, +0.0055] |
| 2 | Logistic regression − MLP, both TF-IDF | +0.0104 | [−0.0053, +0.0259] |
| 1 | Fine-tuned BERT − TF-IDF logistic regression | +0.0735 | [+0.0535, +0.0938] |
| 1 | TF-IDF − Word2Vec, both logistic regression | +0.0281 | [+0.0075, +0.0495] |
| 1 | TF-IDF − frozen BERT, both logistic regression | +0.0381 | [+0.0178, +0.0593] |
| 1 | Word2Vec − frozen BERT, both logistic regression | +0.0100 | [−0.0106, +0.0312] |

Fine-tuned BERT's level-2 test accuracy was 8.03 percentage points above the TF-IDF logistic model. Its macro-F1 lead was smaller, and the paired interval crosses zero. The same applies to the TF-IDF logistic regression and MLP macro-F1 gap. Among fixed representations with logistic regression, TF-IDF led at both levels, with positive intervals against each of the other two. Frozen BERT and Word2Vec exchanged second and third place at level 1, and both intervals for that comparison cross zero.

[Level-2 test metrics](results_44/l2_test_metrics.csv) · [Level-1 test metrics](results_44/l1_test_metrics.csv) · [Bootstrap comparisons](results_44/macro_f1_bootstrap_comparisons.csv)

## Error analysis

The confusion matrix shows the validation-selected level-2 BERT model. Rows are normalized by true-class support, so a row for a rare class can look as prominent as a row for a common class. The table gives selected class supports together with their precision, recall and F1.

![True-class-normalized confusion matrix for fine-tuned BERT on the level-2 test set](figures/level2_confusion_matrix.png)

| Level-2 class | Test support | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Biological sciences | 520 | 0.633 | 0.696 | 0.663 |
| Computer and information sciences | 437 | 0.557 | 0.613 | 0.584 |
| Physical sciences | 392 | 0.638 | 0.689 | 0.663 |
| Basic medicine | 287 | 0.603 | 0.620 | 0.612 |
| Clinical medicine | 283 | 0.635 | 0.756 | 0.690 |
| Chemical engineering | 20 | 0.000 | 0.000 | 0.000 |
| Medical engineering | 19 | 0.000 | 0.000 | 0.000 |
| Other medical sciences | 1 | 0.000 | 0.000 | 0.000 |

The same zero recall has different evidential weight for chemical engineering (20 projects) and other medical sciences (one project). In total, nine of the 39 classes had zero recall for fine-tuned BERT. [Per-class scores for every level-2 model](results_44/l2_per_class_metrics.csv) · [Absolute confusion counts](results_44/level2_confusion_counts.csv)

| BERT level-2 error audit | Count | Share |
|---|---:|---:|
| Project predictions different from the first-label reference | 1,972 / 4,796 | 41.12% of test projects |
| Same level-1 parent | 672 / 1,972 | 34.08% of errors |
| Different level-1 parent | 1,300 / 1,972 | 65.92% of errors |
| Prediction matches another recorded level-2 category of the project | 1,055 / 1,972 | 53.50% of errors |

The alternative-label check is independent of the parent breakdown. The table gives absolute project counts for three of the most frequent directed confusions.

| Reference category | Predicted category | Test projects |
|---|---|---:|
| Biological sciences | Basic medicine | 36 |
| Basic medicine | Biological sciences | 31 |
| Basic medicine | Clinical medicine | 29 |

More than half of all first-label errors recovered another recorded field for that project. These predictions are counted as errors under the required first-label scoring rule.

[Parent breakdown](results_44/hierarchy_errors.csv) · [Directed confusion pairs](results_44/level2_error_pairs.csv)

## Multi-label extension

The first valid code defines a reproducible single-label target, but 67.8% of the labeled projects carry at least two distinct Level-2 categories. We recover the Level-2 ancestors of all valid codes, deduplicate them in their recorded order and reuse the core TF-IDF matrices and project partitions. The observed vocabulary contains 40 categories. *Other social sciences* occurs as an additional label and never as a first label.

| Target check | Result |
|---|---:|
| Level-2 categories observed as first labels / at any position | 39 / 40 |
| Mean distinct categories per labeled project | 2.21 |
| Labeled projects with two or more categories | 67.8% |

![Label counts and frequent training-category pairs](figures/multilabel_cardinality.png)

**A** returns the top category from the core TF-IDF logistic regression. **B** reuses its probabilities and admits every category above or equal to one shared threshold. **C** fits one binary logistic regression per category using every recorded training label. B and C return their highest-scoring category when the threshold would leave the set empty. We select thresholds from 0.05 to 0.60 in steps of 0.05 using validation micro-F1. For C we also compare regularization strengths of 1, 4, 16 and 64.

![Validation micro-F1 across thresholds and regularization strengths](figures/multilabel_threshold_validation.png)

| Method | Selected setting | Test micro-F1 | Test macro-F1 | Exact set match | Mean labels predicted |
|---|---|---:|---:|---:|---:|
| A. Single-label, top 1 | C = 10 | 0.4679 | 0.3087 | 20.00% | 1.00 |
| B. Single-label, threshold | C = 10, threshold 0.10 | 0.5595 | 0.4118 | 16.76% | 1.96 |
| C. One-vs-rest | C = 4, threshold 0.30 | **0.6530** | **0.5250** | **23.44%** | 2.03 |

Micro-F1 pools the individual category decisions. Macro-F1 weights each category equally. Exact match requires the entire set to agree. B recovers more true categories than A at the cost of more imperfect sets. C improves all three measures over A and B. The 95% paired bootstrap interval for C minus A in micro-F1 is [0.1770, 0.1936]. This extension resamples individual test projects (1,000 draws), whereas the core comparison resamples abstract groups.

| Evaluation using only the top prediction | First-label accuracy | First-label macro-F1 | Top prediction matches any recorded label |
|---|---:|---:|---:|
| A. Single-label logistic regression | 50.85% | 0.3636 | 75.06% |
| C. One-vs-rest | 49.73% | 0.3579 | 82.99% |

C’s gain depends on the objective. Its top choice agrees less often with the designated first label, but more often with at least one recorded category. A single shared threshold also trades recall against extra predictions differently across rare and frequent categories. The category vocabulary in this notebook is enumerated from the supplied annotations across splits. This is a fixed-category experiment and does not evaluate discovery of unseen categories.

![Per-category F1 against the number of supporting test projects](figures/multilabel_per_category_gain.png)

[Full test metrics](results_5/multilabel_test_metrics.csv) · [Threshold trials](results_5/multilabel_ovr_validation.csv) · [Paired uncertainty estimates](results_5/multilabel_bootstrap.csv) · [Per-category scores](results_5/multilabel_per_category.csv)

## Conclusion and limitations

TF-IDF was the strongest fixed representation in the matched logistic regression comparison. Fine-tuned BERT led on both hierarchy levels, with a clear macro-F1 advantage over TF-IDF on the coarser level-1 task and an inconclusive advantage on level 2. The per-class scores and the alternative-label audit explain why a single accuracy value misses important parts of the result.

The assignment notes that EuroSciVoc terms were proposed automatically from project descriptions and reviewed by experts. The scores measure agreement with this text-informed annotation process. Choosing the first valid term also discards information about interdisciplinary projects. BERT can lose content beyond its token limit. Several classes have very small test support, and our single split and training seed leave split-to-split and seed-to-seed variation unmeasured. The original notebook emitted Gensim numerical-backend warnings during Word2Vec training, so its saved Word2Vec scores should be interpreted with that run in mind.

## Repository files and local inputs

| Path | Purpose |
|---|---|
| `CORDIS_Final.ipynb` | Main notebook with saved outputs, including the multi-label extension |
| `data/SciVocCodes.xlsx` | Supplied EuroSciVoc taxonomy |
| `data/projects.xlsx` | Local course workbook, excluded by Git |
| `local_data/split_ids.csv` | Project IDs and assignments only, shared across models |
| `colab/` | GPU fine-tuning notebooks for Levels 2 and 1 |
| `figures/`, `results_43/`, `results_44/`, `results_5/` | Report figures and supporting numerical results |
| `scripts/plot_bert_validation.py` | Regenerates the BERT learning curves |
| `requirements.txt`, `.gitignore` | Local package versions and generated-file exclusions |
| [CONTRIBUTIONS.md](CONTRIBUTIONS.md), [presentation/CORDIS.pptx](presentation/CORDIS.pptx) | Team contribution statement and presentation |

The notebook loads the course workbook with `pd.read_excel(data_dir / "projects.xlsx", **read_options)`, where `data_dir = Path("data")`. A reader with the course data can clone the repository, place the workbook in that folder, and run the same code. The published CSVs contain split IDs or analysis results. Raw project records, generated text exports and model weights stay local.

## Reproduce the experiments

Launch a Python 3.12 notebook kernel from the repository root. The local requirements record the available project environment. Install the packages and the English spaCy model before opening the notebook.

```bash
python -m pip install -r requirements.txt
python -m spacy download en_core_web_sm
```
### Download the fine-tuned Level-2 BERT checkpoint

Download [`best_bert.zip`](https://github.com/plankta/Data_Processing_Project/releases/download/v1.0-submission/best_bert.zip) from the `v1.0-submission` release. Save the ZIP without extracting it in the repository root, next to `CORDIS_Final.ipynb`.

To evaluate the released checkpoint, use the validation CSVs in `results_43/` and skip step 2 below. To retrain the model, follow step 2.

| Step | Run and files |
|---|---|
| 1. Local preparation | Copy the course workbook to `data/projects.xlsx`, beside the supplied `data/SciVocCodes.xlsx`. Launch the kernel in the repository root. Open [the main notebook](CORDIS_Final.ipynb) and run through the section 4.3 cell that exports `local_data/colab_train_val.jsonl`. |
| 2. Level-2 Colab | Run [the level-2 Colab notebook](colab/bert_level2.ipynb) with a GPU and upload that JSONL. Save `bert_validation.csv` and `bert_validation_epochs.csv` in `results_43/` and save `best_bert.zip` beside the main notebook. |
| 3. Local level-2 evaluation | Continue the main notebook through the level-1 export. This fits the local models, evaluates level 2 and writes `local_data/cordis_443_level1.json`. |
| 4. Level-1 Colab | Run [the level-1 Colab notebook](colab/bert_level1.ipynb) with a GPU. Upload the level-1 JSON and save the downloaded `l1_bert_test_predictions.csv` in `results_44/`. |
| 5. Final local evaluation | Resume at the level-1 prediction import. Continue through Section 5 in the same kernel to produce the Level-1 control, bootstrap, error analysis, multi-label scores and plots. Run `python scripts/plot_bert_validation.py` from the root to redraw the BERT validation curves from the exported epoch scores. |

Keep `projects.xlsx`, the two abstract exports and the BERT checkpoint local. The supplied aggregate CSVs and figures let readers inspect the reported measurements directly. Hugging Face model files are downloaded on the first run. Frozen encoding and checkpoint inference can use CUDA, Apple MPS or CPU. Runtime and numerical results can vary across hardware and library versions.

## Sources and acknowledgments

- **Course assignment.** *Final project: Thematic analysis of research projects*. Sections 2–4 define the data, target and evaluation. Appendix A.1 is the source for the document-cleaning approach in section 4.2, adapted here to preserve mixed letter–number tokens. Appendix A.2 informed the TF-IDF settings.
- **Data and taxonomy.** The course workbooks derive from the European Commission's CORDIS data and use the EuroSciVoc taxonomy. [CORDIS Horizon 2020](https://data.europa.eu/data/datasets/cordish2020projects) · [EuroSciVoc](https://op.europa.eu/en/web/eu-vocabularies/euroscivoc)
- **Transformer model and training API.** The frozen encoder and both fine-tuning notebooks use the original uncased BERT base checkpoint. The Colab notebooks use the Hugging Face Trainer and dynamic padding interfaces. [BERT model card](https://huggingface.co/google-bert/bert-base-uncased) · [Hugging Face text classification guide](https://huggingface.co/docs/transformers/tasks/sequence_classification)

- **Additional implementation references.** The multi-label experiment follows the course brief, Section 5. The estimator and target encoding use [scikit-learn OneVsRestClassifier](https://scikit-learn.org/stable/modules/generated/sklearn.multiclass.OneVsRestClassifier.html) and [MultiLabelBinarizer](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.MultiLabelBinarizer.html).
- **AI assistance.** ChatGPT assisted with notebook organization, documentation, packaging and preparation of presentation materials.
