# Employee attrition and the accuracy trap

Open Attrition.html offline. Use the sample filters for descriptive counts and the threshold menu to compare models on the same full population. Attrition.png is the LinkedIn graphic. Correlations.png shows Pearson correlations with Yes encoded as 1 for overtime and attrition. Ordinal survey scores are treated as equally spaced.

## Reproduce

From this directory in a Python 3.12 virtual environment run

    python -m pip install -r requirements.txt
    python analyze.py
    python chart.py

The graphic uses Inter or DejaVu Sans. The layout and prose describe this specific snapshot. Update them if the data change.

[IBM source](https://github.com/IBM/employee-attrition-aif360/blob/master/data/emp_attrition.csv) saved as hr.csv. Fictional records for education. All 1,470 IDs were unique, with no missing cells or duplicate rows. Attrition is the label. The 14 predictors in analyze.py omit identifiers, constant columns, age, gender and marital status. This does not guarantee fairness. Other variables may act as proxies.

## Evaluation

Each record received one score from a model trained on four other folds. Stratification preserves class proportions. Scaling and one-hot encoding were fitted inside each training fold. metrics.csv pools out-of-fold predictions. Precision is stored as 0 by convention for the no-positive baseline and displayed as undefined. AP means average precision. The 0.30 cutoff illustrates similar accuracy after comparing thresholds. It was not independently validated or selected for deployment.

importance.csv reports mean ROC AUC loss over five permutations per held-out fold for logistic regression. Correlated features may substitute for one another. Overtime had the largest decrease. groups.csv contains descriptive counts. The overtime groups have 127/416 and 110/1,054 departures respectively. Role mix or other factors may explain the difference.

No departure dates, reasons or prediction horizon are available. This exercise measures classification of simulated records, not prospective performance. Do not use the model to judge employees. A real study would need time-stamped inputs, future validation, bias assessment and a defined purpose for intervention.
