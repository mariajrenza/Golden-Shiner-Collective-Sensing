# The 21 hand-built cases, with light

[`model_checks/01_data_collector.ipynb`](model_checks/01_data_collector.ipynb) is the first model check of [`../../1_school_model/checks/`](../../1_school_model/checks/README.md), adapted by Jacopo Di Paola to the final model, in which speed depends on light. It builds 21 small situations by hand (one rule at a time, repulsion priority, fish on top of each other, walls, recording) and compares each result with the answer worked out from the geometry. All 21 pass. This is the test that the report mentions in Section 2.4.

Open the notebook and choose *Run All* (a few seconds). It imports [`../shiner_model.py`](../shiner_model.py) and the small helpers in [`check_support.py`](check_support.py).
