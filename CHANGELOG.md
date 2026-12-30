# Changelog

## 1.12.0 — work-in-progress checkpoint

Partial code published for continued development. Known issues: STATUS.md.

## 1.11.1 — work-in-progress checkpoint

Partial code published for continued development. Known issues: STATUS.md.

## [1.11.0] - 2026-12-30
### Added
- `automated-hyperparameter-tuning`: Automated Downstream Model Cross-Validation and Feature Ablation
  - `train_lightgbm_cv_roc_auc`: LightGBM cross-validated ROC-AUC for binary classification
  - `train_lightgbm_cv_rmse`: LightGBM cross-validated RMSE for regression
  - `train_xgboost_cv_roc_auc`: XGBoost cross-validated ROC-AUC for binary classification
  - `train_xgboost_cv_rmse`: XGBoost cross-validated RMSE for regression
  - `compute_feature_importance_shap`: SHAP-based feature importance computation
  - `run_evaluation_pipeline`: Full evaluation pipeline for classification and regression
  - `_safe_roc_auc`: Safe ROC AUC computation with single-class guard
  - `_safe_rmse`: Safe RMSE computation with NaN guard
- `test_lightgbm_cv_roc_auc`: LightGBM CV ROC-AUC on synthetic binary dataset
- `test_lightgbm_cv_rmse`: LightGBM CV RMSE on synthetic regression dataset
- `test_xgboost_cv_roc_auc`: XGBoost CV ROC-AUC on synthetic binary dataset
- `test_xgboost_cv_rmse`: XGBoost CV RMSE on synthetic regression dataset
- `test_compute_shap_importance`: SHAP feature importance computation test
- `test_run_evaluation_pipeline_classification`: Full pipeline classification test
- `test_run_evaluation_pipeline_regression`: Full pipeline regression test
- `test_safe_roc_auc_single_class`: Edge case test for single-class y_true
- `test_safe_roc_auc_multi_class`: Edge case test for multi-class y_true
- `test_run_evaluation_pipeline_xgboost_regression`: XGBoost regression full pipeline test

## [1.10.1] - 2026-12-22
### Added
- `test_run_evaluation_pipeline_xgboost_regression` test validating XGBoost regression through the full `run_evaluation_pipeline` API, producing valid RMSE and SHAP importance values.

# Changelog

## 1.10.0 — work-in-progress checkpoint

Partial code published for continued development. Known issues: STATUS.md.

## 1.9.0 — work-in-progress checkpoint

Partial code published for continued development. Known issues: STATUS.md.

## 1.8.0 — work-in-progress checkpoint

Partial code published for continued development. Known issues: STATUS.md.

## 1.7.0 — work-in-progress checkpoint

Partial code published for continued development. Known issues: STATUS.md.

## 1.6.0 — work-in-progress checkpoint

Partial code published for continued development. Known issues: STATUS.md.

## 1.5.0 — work-in-progress checkpoint

Partial code published for continued development. Known issues: STATUS.md.

## 1.4.0 — work-in-progress checkpoint

Partial code published for continued development. Known issues: STATUS.md.

## 1.3.0 — work-in-progress checkpoint

Partial code published for continued development. Known issues: STATUS.md.

### Added
- Streaming Parquet ingestion service (`backend/app/services/streaming_ingestion.py`) with Apache Arrow for large dataset processing without full memory loading.
- Chunked profiling with Welford's online algorithm for numerically stable running variance computation.
- Reservoir sampling for incremental correlation computation with target column.
- API endpoints for Parquet schema inspection (`POST /api/datasets/parquet/schema`), streaming profile (`POST /api/datasets/parquet/profile`), and dataset ingestion (`POST /api/datasets/parquet/ingest`).
- ColumnProfile class supporting both numeric and categorical data types with null handling.

## [1.2.0] - 2026-10-12

### Added
- Complete modular FastAPI backend architecture with `backend/app/main.py`, `backend/app/api/`, `backend/app/services/`, `backend/app/models/`, and `backend/app/core/`.
- Full-stack React + TypeScript + Vite web dashboard with dataset management, candidate hypothesis forge, statistical evaluation dashboard, and pipeline code export.
- Keycloak OIDC authorization-code SSO with PKCE, state/nonce validation, role-based access control (`viewer`, `analyst`, `admin`), and localhost demo mode.
- Keycloak realm configuration export with corporate SAML identity provider brokering documentation.
- Provider-agnostic LLM service supporting OpenAI-compatible, Anthropic messages, Google Gemini, and Ollama with error redaction and deterministic offline core fallback.
- SQLite transactional database layer with audit logging for all mutations.
- Multi-stage Dockerfiles for backend and frontend with non-root execution.
- Docker Compose specification (`compose.yaml`) with Keycloak, persistent volumes, and healthchecks bound to 127.0.0.1.
- End-to-end integration and unit test suite with 21 backend pytest tests and 3 frontend Vitest tests.
- GitHub Actions CI workflow for backend pytest, frontend build/test, and Docker build verification.
- Deterministic offline feature engine (log, scale, quantile bin, ratio, product, frequency, target encoding, cyclical, weekend) with Pearson-based importance ranking, leakage detection, and multicollinearity pruning.

### Fixed
- Generated production pipeline code for target-encoded features (`target_encode`) now emits a self-contained `groupby().transform()` expression computing the Bayesian-smoothed target mean. Previously the emitted expression referenced an undefined `category_mean_map` symbol, raising `NameError` at runtime whenever a target-encoded feature survived pruning and was compiled into a pipeline. The offline evaluation engine (`compute_feature_values`) and the generated pipeline now produce identical results.

## [1.0.0] - 2026-10-07

### Added
- Initial proof-of-concept CLI interface for candidate feature exploration.

---

Alan Vo · [alanvo.net](https://alanvo.net) · [X: @alanvoasi](https://x.com/alanvoasi)
