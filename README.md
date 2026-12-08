# Same Score, Different Needs

**Response-Type-Based Learner Profiling at Scale Using Japan's National Assessment of Academic Ability** — companion repository.

Analysis code, configuration, synthetic test data, item-to-taxonomy mappings and
disclosure-controlled aggregate results for a study that profiles learners by
**official response type** (解答類型) rather than by correctness alone, using
restricted-access micro-data from four rounds (2015, 2018, 2022, 2025) of the
National Assessment of Academic Ability (全国学力・学習状況調査), grade 9
(Japanese, mathematics, science).

Each student's per-item response-type code is linked to the response-type
taxonomy published by the National Institute for Educational Policy Research
(NIER) for that item: which option was chosen, which scoring conditions of a
constructed response were satisfied, whether the answer fell outside the
taxonomy, or was omitted. Latent class models over these question-local types
yield profiles that separate students *matched on total score*, and the profiles
are corroborated by students' own questionnaire reports.

> **Restricted data.** Student-level records were accessed under a restricted
> data-use agreement and **cannot be redistributed**. They are not in this
> repository and never appear in any output here. See
> [`docs/DATA_AVAILABILITY.md`](docs/DATA_AVAILABILITY.md) and
> [`docs/ETHICS_PRIVACY.md`](docs/ETHICS_PRIVACY.md).

## What is (and is not) in this repository

| Included | Not included |
|---|---|
| `src/`, `scripts/`, `tests/`, `Makefile`, `pyproject.toml` — the full pipeline | Student micro-data CSVs, school micro-data, variable dictionaries |
| `config/` — dataset registry (paths only), privacy rules, code values, analysis settings, item-mapping overrides, semantic codebook, questionnaire scales | Any per-student intermediate table (`data/secure/`), model posteriors, class assignments |
| `data/synthetic/` — random synthetic fixtures used by the tests | Restricted outputs (`outputs/restricted/`, `outputs/secure_reports/`) |
| `data/exams/**/*.json` — structured transcriptions of NIER's published response-type tables (answer keys) | Booklet transcriptions and page images of the official test documents |
| `data/mappings/` — item-level (micro-data column ↔ published item) mappings and linkage-validation statistics | Paper drafts and internal working notes |
| `outputs/public/` — disclosure-controlled tables and figures (cells with n < 10 suppressed; audited) | |

## Obtaining the micro-data and re-executing the pipeline

1. Apply for the student and school questionnaire/response micro-data through
   the official data-loan program for the National Assessment of Academic
   Ability operated by Japan's Ministry of Education, Culture, Sports, Science
   and Technology (MEXT) with NIER, and comply with its terms.
2. Place the CSV files (CP932 / Shift-JIS encoded, as delivered) at the paths
   listed in `config/datasets.yaml` (`data/students/`, `data/schools/`). Both
   directories are git-ignored.
3. Install and run:

```bash
python3 -m pip install --user -e ".[analysis,dev]"
make all          # inspect → mapping → validate-linkage → … → figures → privacy-audit
```

The pipeline is deterministic (seeds in `config/analysis.yaml`) and every
script writes a provenance record (input hashes, versions, timestamp) next to
its outputs. Individual stages are listed in the `Makefile`; the linkage
stages (01–03) are the ones to run first when the data arrive:

```bash
make inspect            # 01: non-destructive input inspection (shapes, encodings, column roles)
make mapping            # 02: candidate CSV-column ↔ JSON-item mapping
make validate-linkage   # 03: compare micro-data type shares to published rates
```

## Linkage as a result

Response-type analysis depends on the (micro-data column ↔ published item)
mapping being right, so the mapping is validated, not assumed. Columns are
matched on (year, subject, booklet, item index), never on raw column order.
Of 336 type columns, 314 link to a published item (the remainder are
structural: no 2025 science key was available, and one 2018-science scoring
aspect has no micro-data column). Micro-data type distributions reproduce the
published national rates within 2 percentage points on every type for 306 of
314 items under the base mapping; the eight exceptions are adjudicated
individually in `data/mappings/README.md`. Correctness reconstructed from type
codes agrees with the scored correctness variable for 99.5% of responses.

## Modelling invariants

- A `type_id` is question-local; the same digit on two items shares nothing.
  Cross-item analysis uses a semantic layer derived from the published key text
  (`config/semantic_codebook.yaml`), never the raw id.
- Multiple correct types are never collapsed; omission (無回答) and
  out-of-taxonomy (上記以外) are distinct categories, detected from the key,
  not hard-coded.
- No ordinality is imposed on unordered categories.

## Disclosure control

Every public table carries group sizes; cells below the minimum size in
`config/privacy.yaml` are suppressed; no per-student record, response vector,
questionnaire answer or class assignment is written anywhere. `make
privacy-audit` scans `outputs/public/` and `make release-audit` scans the whole
tree for anything that looks like micro-data. Both run in CI on every push,
together with the test suite, which uses synthetic data only.

```bash
make test             # pytest on data/synthetic/
make privacy-audit    # outputs/public/ only
make release-audit    # entire repository tree
```

## Layout

```
config/                 dataset registry, privacy, code values, analysis settings, mapping overrides, codebooks
src/lak_response_profiles/   io, taxonomy, item_mapping, linkage_validation, preprocessing, latent_class,
                        nominal_irt, matching, semantic_coding, multilevel, replication, privacy, visualization
scripts/                numbered pipeline entry points (01–17), release audit (18), camera-ready analyses (19)
tests/                  synthetic-data-only tests
data/exams/             official answer-key taxonomies (JSON)      data/mappings/   item-level linkage tables
data/synthetic/         synthetic fixtures                          data/students/, data/schools/  (git-ignored)
outputs/public/         disclosure-controlled tables + figures      outputs/restricted/, outputs/secure_reports/ (git-ignored)
docs/                   data availability, ethics & privacy, release checklist
```

## Camera-ready additions (LAK27 / JLA)

In response to the LAK27 reviews, `scripts/19_camera_ready_analyses.py` adds
three aggregate-only analyses (`make camera-ready`); their disclosure-controlled
outputs are `outputs/public/tables/table16`–`table21`:

| Table | Content |
|---|---|
| `table16_incremental_value.csv` | Within score × θ-quartile strata: R² for the persistence self-report from two simple indices (omission share, out-of-taxonomy share), seven semantic features, profile indicators, and their combinations; archetype coefficients with and without the indices |
| `table17_matched_smd_index_bins.csv` | Archetype-vs-peers persistence SMDs under progressively finer stratification (score × θ, + omission-share bin, + out-of-taxonomy-share bin) |
| `table18_replication_nulls.csv` | Cross-year Hungarian-matched cosine on raw and ability-residualized class vectors, non-matched reference, and a feature-permutation null that keeps the matching step |
| `table19_archetype_correspondence.csv` | Whether the omission-heavy / off-taxonomy classes are matched to each other across rounds |
| `table20_exemplar_classes_R4_MATH.csv` | Class-level response-type probabilities and semantic rates for the 2022 mathematics exemplar |
| `table21_concentration_check.csv` | Per unit: maximum class-level standardized partial-credit and distractor rates (no class concentrates partial credit) |
| `table15_meta_analysis_persistence.csv`, `table15a_meta_analysis_inputs.csv` | Persistence meta-analysis recomputed by script 19 with the archetype rule above and a DerSimonian–Laird random-effects estimator (per-unit inputs in 15a); `fig_meta_forest_main.png` is the matching forest plot. `fig9_teacher_report_mock.png` is the synthetic teacher-facing report used in the paper |

Archetype rule used throughout (scripts 14, 16, 19): omission-heavy = class with
the largest model-implied omission share; off-taxonomy = class with the largest
out-of-taxonomy share among the remaining classes.

## Licence

Code, configuration and synthetic data: MIT (see `LICENSE`). Aggregate tables,
figures and item mappings: released for reuse with attribution (CC BY 4.0).
The answer-key JSON files derive from documents published by NIER and remain
subject to NIER's terms of use.

## Citation

[TBD — add the paper reference and a `CITATION.cff` once the article is accepted.]
