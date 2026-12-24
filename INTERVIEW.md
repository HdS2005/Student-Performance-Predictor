# Interview notes: EduRisk

## 30-second pitch
"My final-year project predicted student performance with Logistic Regression, Naive Bayes and Random
Forest in Orange, about 76% accuracy. I rebuilt it as an early-warning tool. The goal isn't the best
accuracy, it's catching the students who are about to fail. I tuned the decision threshold for 85% recall on
the at-risk class, checked that models actually beat a majority baseline with a corrected significance test,
audited it for gender and nationality gaps, and built a dashboard that ranks a class by risk and suggests
which behaviour change would reduce it most."

## Questions you will get
**Why not just report accuracy?** Classes are unbalanced and ordered. A model can have good accuracy and
still miss at-risk students. I report macro-F1, quadratic kappa and at-risk recall.

**How do you know model A is better than B?** Usually I don't. Repeated CV folds overlap, so a plain t-test
is over-confident. I use the Nadeau-Bengio corrected test; if p is large I say they're equivalent and pick the
simpler one.

**What is data leakage here?** The original imputed missing values on the whole dataset before cross-validation.
Here imputation and scaling are inside the pipeline and fitted on training folds only.

**Why not use demographics?** They would let the model "predict" from who a student is, not what they do, and
a teacher can't act on them. I measure with an ablation whether they help, and use them only to audit fairness.

**How did you choose the threshold?** Out-of-fold probabilities, highest cut-off that still catches 85% of
at-risk students. The cost is more false alarms, which I report (precision, flag rate). A teacher chooses the
trade-off; it's a command-line flag.

**Is the what-if causal?** No. It is the model's score changing; it suggests where to look, not what will work.

**What would you do with more time / real deployment?** Validate the threshold on a later cohort, add a
time dimension (risk at week 4 vs week 12 is what makes an alert early), calibrate probabilities, and measure
whether interventions actually helped (A/B or difference-in-differences).

## Full-stack questions
**Why FastAPI + React instead of a notebook or Streamlit?** The user is a teacher, not a data scientist. The API
validates every input (ranges, allowed values), the UI explains results in plain words, and both can be tested
and deployed separately.

**How does the class ranking stay fast?** The what-if suggestion for every student is computed in batch: one
`predict_proba` call per behaviour over the whole class instead of one per student (tested against the
single-student version).

**What did you decide about the design?** Teachers think in registers and margin notes, so the UI is ruled
tables, a flag line on a 0-100% scale, and red only for flagged students. Colour carries meaning, not decoration.

**Security / limits?** CSV size and row caps, server-side validation, no student data is stored.

## Numbers to memorise (fill from your own `reports/results.md`)
- Best model and its macro-F1 ± std: ____
- Majority baseline accuracy: ____ (Medium is the largest class)
- At-risk recall / precision at the chosen threshold, and % of class flagged: ____
- Top 3 features by permutation importance: ____
- Did demographics improve the ablation? ____
- Largest fairness gap (recall or false-alarm) between groups: ____
