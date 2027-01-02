# Evidence recovered on 2027-01-02

The historical CSVs and plot are original local outputs. Their historical training revisions are unknown. EXP-001 uses checkpoints.csv, EXP-002 lejepa.csv, EXP-003 projector.csv, EXP-008 p004.csv, EXP-009 exp009.csv and EXP-010 exp010.csv plus exp010_predictions.csv.

The two Python helpers are exact copies of the P10 run 3 and P13 run 1 submissions. They were absent from those pinned revisions. The later M-014 magnitude check is in the full audit script.

From the project root run `sha256sum -c evidence/SHA256SUMS`. With the original Fieldnotes vault mounted, run `.venv/bin/python -B evidence/audit_experiments.py --full` to replay the original audit. Original experiment run indices remain fixed.
