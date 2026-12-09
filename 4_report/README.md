# 4. The report appendix

| File | What it is |
|---|---|
| [`appendix_1_group_10.ipynb`](appendix_1_group_10.ipynb) | Appendix 1 of the report, as handed in: the model, a demo of the DataCollector, a demo of the experiment, the analysis that gives Table 3 and Figure 3, and the 3D view. Each part says who wrote it and which AI help was used. |
| [`results.csv`](results.csv) | The 420 final runs, as handed in with the notebook. |

To run the notebook, use this folder as the working directory, so that it finds `results.csv` next to it.

The notebook checks the SHA-256 fingerprint of `results.csv` before it uses it. For that reason this copy keeps its original Windows line endings, and [`.gitattributes`](../.gitattributes) tells git never to convert them. The same data, with normal line endings, is in [`../3_final_experiment/experiments/results.csv`](../3_final_experiment/experiments/results.csv). Please do not edit or re-save this file.
