# Who earns more than $50K?

[![CI](https://github.com/piotr-druzdzel/Classification-Salaries-Adult/actions/workflows/ci.yml/badge.svg)](https://github.com/piotr-druzdzel/Classification-Salaries-Adult/actions/workflows/ci.yml)
![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue)

**A compact classification study of the 1994 US census "Adult" data: which model ranks people best, where to put the threshold, whether the probabilities can be trusted, what drives the predictions, and how the errors differ by sex and race.**

The analysis is in [one notebook](adult_income_classification.ipynb) that runs in about a minute. It keeps the official split of the data: 32,561 people for training and model choice, 16,281 for a single final test.

![Precision-recall curves on the test set: gradient boosting lies above logistic regression, k-nearest neighbours and the random forest at almost every recall; at a threshold of 0.38 it finds 75% of the high earners with 69% precision.](images/precision-recall.png)

## In short

- **Gradient boosting ranks people best.** On the test set it reaches a ROC AUC of 0.927 and an average precision of 0.825, against 0.899 and 0.736 for logistic regression. In cross-validation it leads in every fold.
- **Accuracy flatters.** Always answering "≤50K" is already 76.4% accurate, because only 23.6% of the test set earns more. Gradient boosting reaches 87.2%.
- **Class imbalance is a question of the threshold.** A threshold of 0.38, chosen on the training folds, finds 75% of the high earners instead of 65%. Balanced class weights rank people no better and inflate the probabilities: calibration error 0.103 instead of 0.007.
- **Capital gains, marriage, age and education drive the predictions.** Shuffling sex or race changes the average precision by 0.002 or less.
- **The errors differ by group.** The model finds 68% of the female high earners and 76% of the male ones, and wrongly flags 3.5% of the other women and 14.5% of the other men. Dropping sex and race from the model leaves these gaps largely in place.

## Findings

### 1. Gradient boosting ranks high earners best, in every fold

![Strip plot of ROC AUC and average precision on five cross-validation folds: gradient boosting at 0.929 and 0.830, the other three between 0.894 and 0.900, and between 0.732 and 0.748.](images/models.png)

Four model families are compared by 5-fold cross-validation on the training set, each with one fixed, untuned configuration:

| Model | ROC AUC, cross-validated | Average precision, cross-validated | ROC AUC, test | Average precision, test | Accuracy, test |
|:--|--:|--:|--:|--:|--:|
| Baseline: always ≤50K | 0.500 | 0.241 | 0.500 | 0.236 | 76.4% |
| Logistic regression | 0.900 ± 0.002 | 0.740 ± 0.012 | 0.899 | 0.736 | 84.7% |
| k-nearest neighbours | 0.899 ± 0.003 | 0.732 ± 0.008 | 0.896 | 0.726 | 84.7% |
| Random forest | 0.894 ± 0.004 | 0.748 ± 0.007 | 0.891 | 0.740 | 84.6% |
| **Gradient boosting** | **0.929 ± 0.001** | **0.830 ± 0.004** | **0.927** | **0.825** | **87.2%** |

*± is the standard deviation across the five folds. Accuracy at a threshold of 0.5.*

Gradient boosting leads in every fold, by at least 0.027 in ROC AUC and 0.073 in average precision, many times the spread between folds. The other three are close to each other and their order changes with the score, so ranking them would be reading noise. The test scores match the cross-validated ones: the folds gave a fair picture.

### 2. Class imbalance is a question of the threshold

![Precision, recall and F1 against the threshold on out-of-fold training predictions: F1 peaks at 0.38, not at the default of 0.5.](images/threshold.png)

A model that outputs probabilities leaves one decision open: from which probability on to say "more than $50K". The threshold that maximises F1 is chosen on out-of-fold predictions for the training set, so the test set plays no part in it. On the test set it gives:

| Threshold | Precision | Recall | Accuracy |
|:--|--:|--:|--:|
| 0.50 (default) | 76.8% | 65.5% | 87.2% |
| 0.38 (chosen on the training folds) | 69.4% | 75.0% | 86.3% |

The lower threshold finds more of the high earners and pays with more false alarms. Which side of that trade matters more is a choice of the application, not of the model.

### 3. The probabilities can be taken at face value, unless the classes are reweighted

![Reliability diagram on the test set: plain gradient boosting follows the diagonal (ECE 0.007); with balanced class weights the predicted probabilities are far above the observed shares (ECE 0.103).](images/calibration.png)

The predicted probabilities follow the observed shares closely: the expected calibration error on the test set is 0.007. Balanced class weights, a common way to "fix" the imbalance, rank people as well as before (average precision 0.828 against 0.830 in cross-validation) but push every probability up: their calibration error is 0.103 and the cross-validated log loss rises from 0.277 to 0.331. Their effect is that of a lower threshold, paid for with probabilities that no longer mean what they say.

### 4. Capital gains, marriage, age and education drive the predictions

![Permutation importance on the test set: capital gain 0.247, marital status and relationship together 0.166, marital status 0.073, age 0.063, education 0.053; sex and race 0.002 or less.](images/importance.png)

Permutation importance shuffles one column of the test set at a time and measures how much the average precision drops. Capital gains matter most (0.247): only 8.1% of the test set has any, but 62% of them earn more than $50K, against 20% of the rest. Marital status and relationship in the household carry much the same information, so each looks small alone (0.073 and 0.025); shuffled together they drop the score by 0.166. This shows what the model relies on, not what causes a high income.

### 5. The errors differ by sex and race

![Base rate, share flagged, recall, false positive rate and precision by sex and race, with 95% intervals: groups with fewer high earners have both a lower recall and a lower false positive rate.](images/fairness.png)

In this 1994 sample, 30.0% of the men and 10.9% of the women earn more than $50K. At the chosen threshold:

| Test set | Men | Women | Men, model without sex and race | Women, model without sex and race |
|:--|--:|--:|--:|--:|
| Recall: high earners found | 76.3% | 68.0% | 77.5% | 71.0% |
| False positive rate: others wrongly flagged | 14.5% | 3.5% | 15.3% | 4.2% |
| Precision: flags that are right | 69.2% | 70.5% | 68.4% | 67.4% |

Where fewer people earn more than $50K, the model finds a smaller share of the high earners and wrongly flags a smaller share of the rest; its precision is about the same. The same holds for race: for Black people, recall is 62.0% and the false positive rate 3.5%, against 75.9% and 11.3% for White people. The other groups have 480 people or fewer, too few for conclusions. When base rates differ, no single threshold can equalise precision and both error rates at once, so which gap matters depends on the use.

Leaving sex and race out of the model does not remove them. Its average precision is almost the same (0.824 against 0.825), the gap in recall narrows a little, the gap in false positive rate does not, and the other columns predict sex with a ROC AUC of 0.935: the relationship column alone holds "Husband" and "Wife". This is a description of a model on a 1994 sample, not a measure of discrimination.

## Method

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 260, "minNodeWidth": 50, "rankSpacing": 30, "nodeSpacing": 30, "diagramPadding": 10}}}%%
flowchart LR
    A["UCI archive<br/>SHA-256 checked"] --> B["Training set<br/>32,561 people"]
    A --> C["Test set<br/>16,281 people"]
    B --> D["5-fold cross-validation<br/>baseline + 4 model families"]
    B --> E["Out-of-fold predictions<br/>threshold for the best F1"]
    D --> F["Gradient boosting,<br/>refitted on all<br/>training data"]
    E --> F
    F --> G["Test set, used once:<br/>scores, calibration,<br/>importance,<br/>errors by group"]
    C --> G
    G ~~~ pad["...................."]:::pad
    classDef pad fill:none,stroke:none,color:transparent
```

| | |
|:---|:---|
| Features | Age, education (as a rank), hours per week, capital gain and loss, work class, marital status, occupation, relationship, race, sex, native country. The survey weight `fnlwgt` describes the sampling, not the person, and is left out. Unknown values are a category of their own. |
| Models | `DummyClassifier`, `LogisticRegression`, `KNeighborsClassifier` (k = 25), `RandomForestClassifier`, `HistGradientBoostingClassifier` with native categories. Encoding and scaling are part of each pipeline, so they are fitted on the training folds only. |
| Scores | ROC AUC, average precision and log loss, which do not depend on a threshold; accuracy, precision and recall at a stated threshold. |
| Groups | Recall, false positive rate and precision by sex and race, with 95% Wilson intervals. |
| Reproducibility | One seed for every split and model, a lockfile for every dependency, a checksum for every data file. |

## Limits

- **The data are from 1994**, and $50,000 is a nominal threshold of that year.
- **The survey weights are not used.** The numbers describe this sample, not the US population.
- **No tuning.** Every model runs with one fixed configuration; tuning could narrow the gaps between the families.
- **Importance is not causation.** Permutation importance says what this model relies on; related columns share the credit.
- **The group results are descriptive.** The label reflects the pay of 1994, and the smaller groups have wide intervals.

## Data

The [Adult dataset](https://archive.ics.uci.edu/dataset/2/adult) of the UCI Machine Learning Repository, extracted by Barry Becker from the 1994 Census database. It is licensed under [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/). Citation, as the repository asks:

> Becker, B. & Kohavi, R. (1996). Adult [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5XW20

The data are not part of this repository. The notebook downloads the archive from UCI on its first run, checks `adult.data` and `adult.test` against their SHA-256 checksums, and keeps them in `data/`, which git ignores.

## Run it

You need [uv](https://docs.astral.sh/uv/).

```bash
make setup        # install the locked dependencies
make notebook     # download the data, run the notebook, rewrite the charts and results/summary.json
make ci           # lint (the notebook included), types and tests
```

Every chart and every number in this README is written by the notebook, and a test checks that the README quotes `results/summary.json` correctly.

## Project structure

```
adult_income_classification.ipynb   the analysis
src/adult_income/data.py            download with checksums, reading the raw files
src/adult_income/evaluate.py        threshold, calibration, error rates by group, joint permutation
tests/                              tests of the helpers, and of the numbers in this README
results/summary.json                the numbers quoted above, written by the notebook
images/                             the charts above, written by the notebook
```

## License

The code is available under the MIT licence, see [`LICENSE`](LICENSE). The Adult dataset is not covered by it: it is downloaded from the UCI Machine Learning Repository and keeps its own licence (CC BY 4.0).
