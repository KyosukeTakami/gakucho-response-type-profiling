# Item-to-taxonomy mappings and linkage validation (item level, aggregate only)

These tables link each micro-data response-type column (`類型_*`) to one item
in the official answer-key JSON, and record how well the linkage reproduces
the published national response-type rates. No student-level information is
present; every row is one item (or one year/subject/booklet).

| File | Rows | Content |
|---|---|---|
| `item_mapping_candidates.csv` | 314 items | `(year, csv_column) -> item_id`, matched on (year, subject, booklet, item index), never on raw column order. This is the *base* mapping; `config/item_mapping.yaml` applies one provisional override (2018 science 8(3)) and the exclusions on top of it. |
| `item_mapping_summary.csv` | 15 | Mapped column counts per year/subject/booklet. |
| `response_rate_alignment.csv` | 314 items | Per item: max and L1 distance (percentage points) between micro-data type shares and published rates, tolerance flag (2 pp on every type), type ids present on only one side. Computed under the *base* mapping; 306/314 within tolerance. |
| `correct_reconstruction.csv` | 314 items | Agreement between correctness reconstructed from `type_id` and the scored `正誤_*` variable (number compared, agreement rate). |
| `csv_column_roles.csv` | 36 | Column-role counts (type, correctness, questionnaire, ...) per year. |
| `csv_structure_summary.csv` | 4 | Column counts and booklet structure per year. |

## Items outside the 2 pp tolerance (8 of 314, all adjudicated)

| Item | Cause | Handling |
|---|---|---|
| 2018 science `類型_理_25/26/27` | Structural offset: item 8(3) is scored as two aspects in the key but has one micro-data column | Override in `config/item_mapping.yaml` (L1 < 2 pp for every shifted column), flagged provisional |
| 2022 science 4(1), 5(1), 5(3), 8(1) | Published rates missing or not summing to 100% (91%, null, 71%, 131%); micro-data consistent; correctness reconstruction 100% | Mapping kept; published rate not used as validation target (`json_rate_unreliable`) |
| 2022 mathematics 7(1) | Marginal (2.07 pp) | Kept |
