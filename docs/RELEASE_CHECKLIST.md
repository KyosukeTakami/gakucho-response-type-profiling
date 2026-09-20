# Release checklist (complete before the first public push)

Items marked **DECIDE** need a decision by the research team; items marked
**VERIFY** are mechanical checks.

## Content decisions

- [ ] **DECIDE** Redistribution of `data/exams/**/*.json` (structured
      transcriptions of NIER's published response-type tables, including the
      verbatim `correct_condition` / example texts). The data-availability
      statement promises mappings "where redistribution is permitted"; confirm
      NIER's terms allow this. If not, delete the JSON files, keep
      `data/exams/README.md`, and document how to obtain the commentary
      documents. `config/datasets.yaml` paths can stay.
- [ ] **DECIDE** Licence: `LICENSE` is MIT with a `[TBD]` copyright holder;
      README states CC BY 4.0 for aggregates/mappings. Fill in the holder or
      change the licence.
- [ ] **DECIDE** Anonymity: the GitHub account and commit author reveal the
      authors. If the paper is under double-blind review, publish after
      acceptance or via an anonymised mirror.
- [ ] **DECIDE** `config/questionnaire_scales.yaml` reproduces questionnaire
      item wordings taken from the official variable dictionary. The
      questionnaire text itself is public, but confirm this is acceptable under
      the data-use agreement.
- [ ] **DECIDE** Provisional items: the 2018-science 8(3) mapping override and
      the four 2022-science items with unreliable published rates are flagged
      in `config/item_mapping.yaml`. Confirm with the data provider or leave
      flagged as provisional (the paper says provisional).
- [ ] **DECIDE** Fill in `docs/DATA_AVAILABILITY.md` `[TBD]` (official provider
      name and application procedure) and `README.md` citation.

## Mechanical checks

- [ ] **VERIFY** `make release-audit` passes (no micro-data signatures, no
      parquet/xlsx, no forbidden paths, public tables pass the cell-size audit).
- [ ] **VERIFY** `make test` passes on synthetic data.
- [ ] **VERIFY** `git ls-files | grep -E 'students|schools|secure|restricted'`
      returns nothing.
- [ ] **VERIFY** `git ls-files -z | xargs -0 du -ch | tail -1` is a few MB (no
      accidental large binaries).
- [ ] **VERIFY** No personal names, e-mail addresses or absolute home paths in
      tracked files (`git grep -n -E '/home/|@.*\.(ac\.jp|com)'`).
- [ ] **VERIFY** CI (`.github/workflows/ci.yml`) is green on the first push.

## After publication

- [ ] Add `CITATION.cff` and the DOI of the paper.
- [ ] Tag the release used for the paper (e.g. `v1.0-lak27`).
- [ ] Optional: archive the tagged release on Zenodo for a DOI.
