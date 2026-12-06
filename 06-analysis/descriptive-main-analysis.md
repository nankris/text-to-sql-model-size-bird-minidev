# Descriptive collected D1 analysis

Source: 05-runs/20261202-122747-descriptive_main_scoring-s0-ge4b-d1-100. Single collected ge4b D1 slice, not a complete ladder.

EX 21/100 = 0.210000, Wilson 95% [0.14165654, 0.29979969].
Percentile bootstrap B=10000 seed=0: (0.21, 0.13, 0.29).
SQL executed 86; gold errors zero; extraction disagreement zero.
The earlier Qwen pilot paired difference q14b minus q7b is (0.05, -0.075, 0.175), B=10000 seed=0.

No E4B cross sample effect, size ranking, primary saturation or floor decision is made. Remaining main comparative runs are held pending budget reconciliation; this is not a permanent ladder STOP decision. Source hashes and locators are in claims.json. The earlier pilot and collected main slice are never pooled. Wilson intervals and item bootstrap do not capture generation repeat variability. A separate independent verification is pending. Cost attribution is omitted because the allocation estimate and official quota delta require reconciliation.

Reproduce with score_collected_main.py then export_collected_report.py, from ~/ml through uv run python. All raw input outputs and database hashes are recorded in main-d1-scoring-config.json. Frozen score.py, extract.py and pilot_score.py are unchanged. Drafts remain local and unpublished. The existing full pipeline verification file is not updated to PASS by this export.
