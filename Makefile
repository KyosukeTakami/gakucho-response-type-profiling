PY ?= python3

.PHONY: setup inspect mapping validate-linkage report privacy-audit release-audit test all clean-outputs
.PHONY: baselines response-type-lca nominal-irt same-score semantic multilevel replication secure-table

## --- Milestone 1: linkage validation (implemented) -----------------------
setup:            ## install deps into the user site
	$(PY) -m pip install --user -e .

inspect:          ## 01: non-destructive input inspection
	$(PY) scripts/01_inspect_inputs.py

mapping:          ## 02: build candidate CSV<->JSON item mapping
	$(PY) scripts/02_build_item_mapping.py

validate-linkage: ## 03: compare micro-data type shares to JSON rates
	$(PY) scripts/03_validate_linkage.py

report:           ## 13: build internal data-linkage report
	$(PY) scripts/13_build_reports.py

privacy-audit:    ## 12: audit outputs/public for disclosure violations
	$(PY) scripts/12_privacy_audit.py

camera-ready:     ## 19: camera-ready analyses (incremental value, replication nulls)
	$(PY) scripts/19_camera_ready_analyses.py

release-audit:    ## 18: audit the whole tree for restricted-data signatures
	$(PY) scripts/18_audit_release.py

test:             ## run tests (synthetic data only)
	$(PY) -m pytest -q

## --- Milestones 2-3: main analyses ---------------------------------------
secure-table:     ## 04: build secure long-form response tables
	$(PY) scripts/04_build_secure_long_table.py

baselines:        ## 05: total score, binary LCA, 2PL
	$(PY) scripts/05_run_baselines.py

response-type-lca: ## 06: multicategory LCA + model selection + comparison
	$(PY) scripts/06_fit_response_type_lca.py

nominal-irt:      ## 07: Nominal Response Model + omission overdispersion
	$(PY) scripts/07_fit_nominal_irt.py

same-score:       ## 08: same-score different-profile analysis
	$(PY) scripts/08_same_score_analysis.py

semantic:         ## 09: semantic features + draft codebook + class profiles
	$(PY) scripts/09_semantic_feature_analysis.py

multilevel:       ## 10: questionnaire/school association models
	$(PY) scripts/10_fit_multilevel_models.py

replication:      ## 11: cross-year / cross-subject replication
	$(PY) scripts/11_cross_year_replication.py

figures:          ## 14: public disclosure-controlled figures + tables
	$(PY) scripts/14_build_public_outputs.py

all: inspect mapping validate-linkage secure-table baselines \
     response-type-lca nominal-irt same-score semantic multilevel \
     replication figures report privacy-audit

clean-outputs:    ## remove generated restricted outputs (keeps public/)
	rm -f outputs/restricted/tables/* outputs/secure_reports/*
