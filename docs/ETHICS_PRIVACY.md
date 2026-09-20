# Ethics & Privacy (paper section draft)

Student-level NAAA micro-data was accessed under a restricted data-use
agreement with the data provider [TBD: official name]. The unit of analysis is
the response process, but the unit of reporting is always the aggregate:

- No row-level records, per-student response vectors, or per-student
  questionnaire answers appear in any output, log, report, or figure.
- All published tables carry group sizes; cells with n < 10 are suppressed
  before release (`config/privacy.yaml`), percentages are rounded, and no
  cross-tabulation exceeds two dimensions.
- The micro-data contains no school identifier; the pseudo-school clusters we
  construct for statistical purposes (identical school-questionnaire vectors)
  are never reported at cluster level, only as variance components and
  cluster-robust standard errors.
- Public outputs (`outputs/public/`) are separated from restricted outputs and
  pass an automated privacy audit (identifier columns, minimum cell sizes)
  before release; the audit is part of the released pipeline and re-runs in CI
  on synthetic data.
- Latent profiles are statistical summaries, not labels for individuals. We
  report model parameters and class-level aggregates; we do not release
  individual class assignments. In any operational use, profile information
  should reach learners through supportive instructional action, not tracking
  or public labeling — misuse of "omission-prone" as a fixed student attribute
  would invert the purpose of this work.
- The analysis was conducted for research into assessment analytics; findings
  are associations between aggregate profiles and self-reported
  characteristics and must not be read as individual diagnoses or causal
  claims.
