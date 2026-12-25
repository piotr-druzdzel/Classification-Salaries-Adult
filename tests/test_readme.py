"""The README quotes numbers from results/summary.json, which the notebook writes.

Each expected snippet below is built from the results file, so a rerun of the notebook that
changes a number makes this test fail until the README says the same.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
README = (ROOT / "README.md").read_text(encoding="utf-8")
RESULTS: dict[str, Any] = json.loads((ROOT / "results" / "summary.json").read_text("utf-8"))

BASELINE, BEST = "Baseline: always ≤50K", "Gradient boosting"
OTHERS = ["Logistic regression", "k-nearest neighbours", "Random forest"]


def model_row(name: str) -> str:
    cv, test = RESULTS["cross_validation"][name], RESULTS["test"][name]
    if name == BASELINE:
        cells = [f"{cv['roc_auc']['mean']:.3f}", f"{cv['average_precision']['mean']:.3f}"]
    else:
        cells = [
            f"{cv[metric]['mean']:.3f} ± {cv[metric]['std']:.3f}"
            for metric in ("roc_auc", "average_precision")
        ]
    cells += [
        f"{test['roc_auc']:.3f}",
        f"{test['average_precision']:.3f}",
        f"{test['accuracy']:.1%}",
    ]
    if name == BEST:
        cells, name = [f"**{cell}**" for cell in cells], f"**{name}**"
    return "| " + " | ".join([name, *cells]) + " |"


def snippets() -> list[str]:
    r = RESULTS
    cv, test = r["cross_validation"], r["test"]
    at_half, at_chosen = r["threshold"]["at_0.5"], r["threshold"]["at_chosen"]
    chosen = r["threshold"]["chosen"]
    weights, importance, gain = r["balanced_weights"], r["importance"], r["capital_gain"]
    men, women = r["by_sex"]["Male"], r["by_sex"]["Female"]
    blind = r["without_sex_and_race"]
    blind_men, blind_women = blind["by_sex"]["Male"], blind["by_sex"]["Female"]
    white, black = r["by_race"]["White"], r["by_race"]["Black"]
    small_groups = [group for name, group in r["by_race"].items() if name not in ("White", "Black")]
    other_auc = [cv[name]["roc_auc"]["mean"] for name in OTHERS]
    other_ap = [cv[name]["average_precision"]["mean"] for name in OTHERS]

    return [
        # Data
        f"{r['data']['train_rows']:,} people for training",
        f"{r['data']['test_rows']:,} for a single final test",
        f"Training set<br/>{r['data']['train_rows']:,} people",
        f"Test set<br/>{r['data']['test_rows']:,} people",
        # In short
        f"ROC AUC of {test[BEST]['roc_auc']:.3f} and an average precision of "
        f"{test[BEST]['average_precision']:.3f}, against {test[OTHERS[0]]['roc_auc']:.3f} and "
        f"{test[OTHERS[0]]['average_precision']:.3f} for logistic regression",
        f"already {test[BASELINE]['accuracy']:.1%} accurate, because only "
        f"{r['data']['test_share_over_50k']:.1%} of the test set earns more",
        f"Gradient boosting reaches {test[BEST]['accuracy']:.1%}.",
        f"A threshold of {chosen:.2f}, chosen on the training folds, finds "
        f"{at_chosen['recall']:.0%} of the high earners instead of {at_half['recall']:.0%}",
        f"calibration error {weights['test_ece']:.3f} instead of {weights['plain_test_ece']:.3f}",
        f"by {max(importance['sex'], importance['race']):.3f} or less",
        f"finds {women['tpr']:.0%} of the female high earners and {men['tpr']:.0%} of the male "
        f"ones, and wrongly flags {women['fpr']:.1%} of the other women and {men['fpr']:.1%}",
        # Finding 1
        *[model_row(name) for name in [BASELINE, *OTHERS, BEST]],
        f"by at least {r['smallest_fold_lead']['roc_auc']:.3f} in ROC AUC and "
        f"{r['smallest_fold_lead']['average_precision']:.3f} in average precision",
        f"gradient boosting at {cv[BEST]['roc_auc']['mean']:.3f} and "
        f"{cv[BEST]['average_precision']['mean']:.3f}, the other three between "
        f"{min(other_auc):.3f} and {max(other_auc):.3f}, and between {min(other_ap):.3f} and "
        f"{max(other_ap):.3f}",
        # Finding 2
        f"at a threshold of {chosen:.2f} it finds {at_chosen['recall']:.0%} of the high earners "
        f"with {at_chosen['precision']:.0%} precision",
        f"F1 peaks at {chosen:.2f}",
        f"| 0.50 (default) | {at_half['precision']:.1%} | {at_half['recall']:.1%} | "
        f"{at_half['accuracy']:.1%} |",
        f"| {chosen:.2f} (chosen on the training folds) | {at_chosen['precision']:.1%} | "
        f"{at_chosen['recall']:.1%} | {at_chosen['accuracy']:.1%} |",
        # Finding 3
        f"(ECE {weights['plain_test_ece']:.3f})",
        f"(ECE {weights['test_ece']:.3f})",
        f"expected calibration error on the test set is {weights['plain_test_ece']:.3f}",
        f"(average precision {weights['cv_average_precision']:.3f} against "
        f"{cv[BEST]['average_precision']['mean']:.3f} in cross-validation)",
        f"their calibration error is {weights['test_ece']:.3f} and the cross-validated log loss "
        f"rises from {weights['plain_cv_log_loss']:.3f} to {weights['cv_log_loss']:.3f}",
        # Finding 4
        f"capital gain {importance['capital_gain']:.3f}, marital status and relationship "
        f"together {r['importance_household_together']:.3f}, marital status "
        f"{importance['marital_status']:.3f}, age {importance['age']:.3f}, education "
        f"{importance['education_num']:.3f}",
        f"Capital gains matter most ({importance['capital_gain']:.3f})",
        f"only {gain['test_share_with_any']:.1%} of the test set has any, but "
        f"{gain['share_over_50k_with_any']:.0%} of them earn more than $50K, against "
        f"{gain['share_over_50k_without']:.0%} of the rest",
        f"({importance['marital_status']:.3f} and {importance['relationship']:.3f})",
        f"drop the score by {r['importance_household_together']:.3f}",
        # Finding 5
        f"{men['base_rate']:.1%} of the men and {women['base_rate']:.1%} of the women",
        f"| Recall: high earners found | {men['tpr']:.1%} | {women['tpr']:.1%} | "
        f"{blind_men['tpr']:.1%} | {blind_women['tpr']:.1%} |",
        f"| False positive rate: others wrongly flagged | {men['fpr']:.1%} | {women['fpr']:.1%} | "
        f"{blind_men['fpr']:.1%} | {blind_women['fpr']:.1%} |",
        f"| Precision: flags that are right | {men['precision']:.1%} | "
        f"{women['precision']:.1%} | {blind_men['precision']:.1%} | "
        f"{blind_women['precision']:.1%} |",
        f"recall is {black['tpr']:.1%} and the false positive rate {black['fpr']:.1%}, against "
        f"{white['tpr']:.1%} and {white['fpr']:.1%} for White people",
        f"{max(group['n'] for group in small_groups)} people or fewer",
        f"almost the same ({blind['test_average_precision']:.3f} against "
        f"{test[BEST]['average_precision']:.3f})",
        f"predict sex with a ROC AUC of {blind['sex_predicted_roc_auc']:.3f}",
    ]


@pytest.mark.parametrize("snippet", snippets())
def test_the_readme_quotes_the_results_of_the_notebook(snippet: str) -> None:
    assert snippet in README


def test_the_lead_of_gradient_boosting_is_real_in_every_fold() -> None:
    # The README says gradient boosting leads "in every fold": the smallest lead is positive.
    assert all(lead > 0 for lead in RESULTS["smallest_fold_lead"].values())
