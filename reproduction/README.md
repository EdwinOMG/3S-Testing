# 3S Testing reproduction (Adult dataset)

This is my fork for the CS 536 final project. The paper is "Can You Rely on Your Model Evaluation? Improving Model Evaluation with Synthetic Test Data" by van Breugel, Seedat, Imrie and van der Schaar (NeurIPS 2023). The original code is at https://github.com/vanderschaarlab/3S-Testing

## What the paper does

To check if a model works fairly for everyone, you test it on different groups of people. But small groups only have a few rows in the test set, so the accuracy you measure for them is noisy and unreliable. The paper's fix, called 3S, trains a generator on test data and uses it to create synthetic rows for those small groups. This allows for a better estimate of the model's accuracy on them.

## What I ran

I ran the authors' notebook (`use_cases/small_subgroup_adult.ipynb`) without changing it on the UCI Adult dataset, on Google Colab with a free T4 GPU. My own computer blocked the python install which led me to use Google Colab instead. The full run took around 30 minutes, with training the generators taking the longest.

I only ran the first part of their notebook (cells 0-15, before the "Coverage helper" section). Thats the small subgroup experiment, which is figure 4 in the paper.

## How to run it

Baseline:
1. Open 3S_Adult_Colab.ipynb in Colab
2. Runtime > Change runtime type > T4 GPU
3. Run the cells in order. The install cell downloads the authors' repo and installs Python 3.8 with the package versions in lock.txt. The data cell downloads Adult.
4. Takes around 30 min. Results go to results/adult_rf_acc.csv

Hypotheses:
1. Open 3S_Hypotheses_Colab.ipynb in Colab with a T4 GPU
2. Run the cells in order. It runs hypotheses.py, which runs the authors' cells 4 times (control, H1, H2, H3)
3. Takes around 40 min. Results go to results/ and the log goes to logs/hyp_log.txt

## Files

- `3S_Adult_Colab.ipynb` - baseline notebook
- `3S_Hypotheses_Colab.ipynb` - hypothesis notebook
- `hypotheses.py` - the script that runs the hypothesis tests
- `lock.txt` - package versions (config)
- `logs/hyp_log.txt` - log from the hypothesis run (also includes the baseline rerun as a control)
- `results/` - all the result csvs, plus hypotheses_summary.json which has the overlap numbers and per run accuracies

## Baseline results

Numbers are error compared to the oracle (lower is better), averaged through 5 runs, using the random forest and grouping by race.

| Group | 3S | 3S+ | MBM | Dtest |
|---|---|---|---|---|
| 1 (86%) | 3.34 ± 0.49 | 3.31 ± 0.95 | 13.06 ± 5.13 | 9.16 ± 4.48 |
| 2 (9%) | 5.97 ± 0.25 | 5.96 ± 0.34 | 9.20 ± 3.53 | 5.85 ± 3.18 |
| 3 (3%) | 2.14 ± 0.69 | 2.49 ± 0.82 | 16.63 ± 4.98 | 13.59 ± 5.34 |
| 4 (1%) | 2.89 ± 0.38 | 2.82 ± 0.40 | 17.68 ± 7.82 | 7.10 ± 3.93 |
| 5 (1%) | 0.41 ± 0.32 | 0.39 ± 0.29 | 12.33 ± 3.33 | 8.72 ± 0.00 |

This matches what the paper shows in Figure 4. 3S beat the real test data in 4 out of 5 of the groups (group 2 was basically a tie) and beat MBM in every group

A couple differences from the paper - I did 5 runs since thats what their notebook uses (the paper says 10), and I used a T4 on Colab instead of their RTX 3080.

## Hypothesis 1: train/test leakage

I think the code trains the models once, but then re-splits the data for runs 2-5, so some of the test rows in those runs were already used for training. That would make the real test data look worse than it really is, and 3S look better.

In runs 2-5, about 72% of the test rows had been used for training (run 1 was 0%, then 72.1%, 71.4%, 72.0%, 72.9%). Because of this, the real test set said the model was 91.7% accurate even though it was more like 80.1%.

After I fixed the split so the test rows were never trained on, the real test data had the lowest error on the big groups, while 3S still did better on the two smallest groups:

| Group | 3S | Dtest (their split) | Dtest (fixed split) |
|---|---|---|---|
| 1 (86%) | 2.75 | 9.16 | 0.57 |
| 2 (9%) | 6.49 | 5.85 | 1.93 |
| 3 (3%) | 2.24 | 13.59 | 2.49 |
| 4 (1%) | 1.97 | 7.10 | 5.10 |
| 5 (1%) | 0.62 | 8.72 | 4.47 |

So H1 was right. The leak made 3S look better on big groups than it really is, but the paper's main claim that 3S helps on small groups still held up.

## Hypothesis 2: logistic regression instead of random forest

If 3S actually works, it should still beat the real test data on small groups even with a different model

| Group | 3S | Dtest |
|---|---|---|
| 1 (86%) | 3.90 | 1.09 |
| 2 (9%) | 6.14 | 3.25 |
| 3 (3%) | 2.47 | 4.91 |
| 4 (1%) | 5.31 | 7.16 |
| 5 (1%) | 4.17 | 4.76 |

This was somewhat right. 3S was better on the 3 smallest groups but worse on the 2 biggest. The real test data did well here even with the leaky split, since logistic regression doesn't memorize its training rows the way a random forest does. That lines up with H1 as well

## Hypothesis 3: grouping by sex instead of race

3S should still beat the real test data if you group people a different way.

| Group | 3S | 3S+ | Dtest |
|---|---|---|---|
| 1 (68%) | 19.74 | 6.03 | 11.13 |
| 2 (32%) | 7.15 | 6.01 | 5.00 |

This one was wrong. 3S did a lot worse than the real test data, especially on the bigger group. 3S+ (synthetic + real data) brought it down to around 6. This run still used their leaky split though, so it's not a totally fair comparison.

## What I changed

I didn't edit any of the authors' code. Everything I added is in this `reproduction/` folder. `hypotheses.py` runs their cells and only changes:
H1: the test split in run_analysis and the MBM split, so the test rows only come from rows the models never trained on
H2: models = ['rf'] to`models = ['lr']
H3: column_metric = "race" to column_metric = "sex"
