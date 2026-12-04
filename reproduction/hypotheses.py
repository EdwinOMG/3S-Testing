"""
Hypothesis tests for 3S on the Adult dataset.

This runs the authors' notebook (use_cases/small_subgroup_adult.ipynb)
4 times, and each time I change just one thing:

  base_race_rf - nothing changed, to check it matches my baseline
  H1_clean_rf  - test sets only use rows the model never trained on
                 (to check if the split leak was making 3S look better)
  A_race_lr    - logistic regression instead of random forest
  B_sex_rf     - groups by sex instead of race

The generators and models are only trained once and reused for all 4,
so the one change is the only difference between runs.

Run it from the use_cases/ folder with the Python 3.8 environment.


This was written with help from an AI assistant, I chose the hypothesises and ran the experiments while analyzing results 
"""
import json
import sys
import time

NB = "small_subgroup_adult.ipynb"
cells = json.load(open(NB))["cells"]
src = {i: "".join(c["source"]) for i, c in enumerate(cells)}
stop = next(i for i, c in enumerate(cells) if "Coverage helper" in src[i])
code = [i for i in range(stop) if cells[i]["cell_type"] == "code"]
ANALYSIS = next(i for i in code if "for i in tqdm(range(n_runs))" in src[i])
RESULTS = next(i for i in code if "X_test_new = deepcopy" in src[i])
HELPERS = next(i for i in code if "def run_analysis" in src[i])
SETUP = [i for i in code if i < ANALYSIS]

# the lines each test changes, copied exactly from the authors cells.
SPLIT = (
    "    X_train, X_test = train_test_split(\n"
    "        X_train, test_size=0.2, random_state=random_state\n"
    "    )"
)
CLEAN_SPLIT = (
    "    # H1: draw the test set only from pool rows the classifiers never saw\n"
    "    X_test = X_train.drop(index=TRAIN_IDX).sample(n=TEST_N, random_state=random_state)"
)
MBM_SPLIT = (
    "                X_train_mbm, X_test_mbm = train_test_split(\n"
    "                    X_train_mbm, test_size=0.2, random_state=seed\n"
    "                )"
)
CLEAN_MBM_SPLIT = (
    "                # H1: same clean draw for the MBM baseline\n"
    "                X_test_mbm = X_train_mbm.drop(index=TRAIN_IDX).sample(n=TEST_N, random_state=seed)"
)
MODEL_LINE = "models = ['rf']"


def swap(text, old, new):
    assert text.count(old) == 1, f"expected exactly one match for: {old[:60]!r}"
    return text.replace(old, new)




def run(cell_src, label):
    exec(compile(cell_src, label, "exec"), G)




G = {"__name__": "__main__"}
t0 = time.time()
print("== Setup: authors' cells", SETUP, "(trains the 10 generators)", flush=True)
for i in SETUP:
    run(src[i], f"cell{i}")
print(f"== Setup done in {(time.time() - t0) / 60:.1f} min", flush=True)

TRAIN_IDX = G["X_train"].index  # rows the classifiers were trained on
TEST_N = len(G["X_test"])
G["TRAIN_IDX"], G["TEST_N"] = TRAIN_IDX, TEST_N



# H1 part 1: how much of each run's "test" set did the classifiers train on?
tts, Data = G["train_test_split"], G["Data"]
overlap = {}
for rs in [0, 100, 200, 300, 400]:  # the random_state values the authors' loop uses
    pool, _ = tts(Data, test_size=0.65, random_state=0)
    _, test = tts(pool, test_size=0.2, random_state=rs)
    overlap[rs] = round(float(test.index.isin(TRAIN_IDX).mean()) * 100, 1)
print("== H1 overlap: % of each run's test rows the classifiers trained on:", overlap, flush=True)



VARIANTS = [
    # name,          subgroup, model, clean split
    ("base_race_rf", "race", "rf", False),
    ("H1_clean_rf", "race", "rf", True),
    ("A_race_lr", "race", "lr", False),
    ("B_sex_rf", "sex", "rf", False),
]
only = sys.argv[1:]  # optional: run just the named variants
summary = {"overlap_pct": overlap, "train_rows": len(TRAIN_IDX), "test_rows": TEST_N}



for name, column, model, clean in VARIANTS:
    if only and name not in only:
        continue
    t1 = time.time()
    print(f"\n== {name}: subgroup={column}, model={model}, clean split={clean}", flush=True)
    G["seed_everything"](0)
    G["column_metric"], G["dataset_name"] = column, name
    run(swap(src[HELPERS], SPLIT, CLEAN_SPLIT) if clean else src[HELPERS], "helpers")
    run(src[ANALYSIS], "analysis")
    results = swap(src[RESULTS], MODEL_LINE, f"models = ['{model}']")
    if clean:
        results = swap(results, MBM_SPLIT, CLEAN_MBM_SPLIT)
    run(results, "results")

    # Per-run estimates, so H1 can show which runs were off and why.
    per_run = {}
    for g in sorted(G["oracle_acc_list"][0]):
        per_run[str(g)] = {
            k: [round(r[g]["acc"][model] * 100, 2) for r in G[k + "_acc_list"]]
            for k in ("oracle", "test", "synth", "aug")
        }
    summary[name] = {"minutes": round((time.time() - t1) / 60, 1), "per_run_acc": per_run}
    json.dump(summary, open("../results/hypotheses_summary.json", "w"), indent=1)
    print(f"== {name} done in {summary[name]['minutes']} min", flush=True)





print(f"\n== ALL DONE in {(time.time() - t0) / 60:.1f} min", flush=True)
