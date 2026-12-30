# Building Decision Trees

A progressive educational project that builds decision-tree learning from scratch, starting from a one-split categorical stump and extending it to mixed numerical and categorical splits, recursive growth, learned missing-value routing and a small gradient boosting ensemble.

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white) ![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white) ![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg) [![Kaggle](https://img.shields.io/badge/Kaggle-Notebook-20BEFF?logo=kaggle&logoColor=white)](https://www.kaggle.com/code/lucalullo/building-decision-trees)

[Kaggle notebook](https://www.kaggle.com/code/lucalullo/building-decision-trees) · [GitHub repository](https://github.com/lucalullo/building-decision-trees) · [Technical report](project-report.pdf)

[![Project roadmap and architecture](project-infographic.png)](project-infographic.png)

## Overview

The Kaggle Titanic dataset provides a constant practical setting. The split candidates, weighted mean squared error, gain, leaf predictions, recursive learning and residual updates are implemented explicitly. The final notebook fits shallow trees to residuals instead of invoking a ready-made decision-tree or boosting estimator.

## Current capabilities

- Extract passenger titles and distinguish numerical and categorical features.
- Generate categorical equality rules and numerical midpoint threshold candidates.
- Rank splits by weighted-MSE reduction and learn constant leaf predictions.
- Grow recursive trees with stopping rules and learn per-node missing-value routing.
- Fit an additive ensemble of residual trees and prepare binary predictions for a Titanic submission.

## Architecture

The final version is summarized below.

```text
Titanic features + target
    → categorical equality / numerical midpoint candidates
    → weighted MSE and gain → choose split + missing-value direction
    → recursive tree with constant leaf estimates
    → initialize score = mean(target)
    → fit 5 shallow trees to residuals (depth 2, learning rate 0.1)
    → threshold final score at 0.5 → submission predictions
```

## Version guide

The sequence is organized by version. Each original export has its own detailed report and visual explanation.

| Version | Focus | Notebook | Report | Infographic |
| --- | --- | --- | --- | --- |
| V01 | **Categorical decision stump** - Build a single split by comparing equality conditions on Titanic features. | [Notebook](v01-categorical-decision-stump/building-decision-trees.ipynb) | [PDF](v01-categorical-decision-stump/version-report.pdf) | [PNG](v01-categorical-decision-stump/version-infographic.png) |
| V02 | **Mixed decision stump** - Support both categorical equality and numerical threshold candidates. | [Notebook](v02-mixed-decision-stump/building-decision-trees.ipynb) | [PDF](v02-mixed-decision-stump/version-report.pdf) | [PNG](v02-mixed-decision-stump/version-infographic.png) |
| V03 | **Recursive decision tree** - Extend the mixed-feature stump to a tree with repeated local split selection. | [Notebook](v03-recursive-decision-tree/building-decision-trees.ipynb) | [PDF](v03-recursive-decision-tree/version-report.pdf) | [PNG](v03-recursive-decision-tree/version-infographic.png) |
| V04 | **Missing-aware decision tree** - Learn how to route missing numerical features rather than rely on a fixed median fill. | [Notebook](v04-missing-aware-decision-tree/building-decision-trees.ipynb) | [PDF](v04-missing-aware-decision-tree/version-report.pdf) | [PNG](v04-missing-aware-decision-tree/version-infographic.png) |
| V05 | **Simple gradient boosting** - Fit successive trees to residuals and combine scaled updates. | [Notebook](v05-simple-gradient-boosting/building-decision-trees.ipynb) | [PDF](v05-simple-gradient-boosting/version-report.pdf) | [PNG](v05-simple-gradient-boosting/version-infographic.png) |

## Observed results

V01’s saved best split is `Title == "mr"`, with gain 0.071335 and leaf estimates around 0.156673 and 0.697861.

In V04, the training set has no missing `Fare` values. At 26.26875, both directions give the same gain, so the first direction checked (left) wins the tie. The training set has 177 missing `Age` values. At the 32.5 split, the tree routes missing ages to the right.

V05 stores five residual trees and produces a submission preview. The notebook outputs do not establish an independent leaderboard score.

## Getting started

### Requirements

Python 3, Jupyter and pandas.

Install the main dependencies in a suitable Python environment if running locally. The requirements are indicative, not a version lock.

```bash
pip install jupyter pandas
```

### Data and execution

Attach the [Titanic train and test data](https://www.kaggle.com/competitions/titanic). The original notebooks read `/kaggle/input/competitions/titanic/`. Competition files are not included.

For the hosted environment, open the Kaggle notebook linked above and attach any required inputs. For local study, clone or download the repository and start Jupyter in the project directory:

```bash
jupyter notebook
```

For example, open:

```text
v05-simple-gradient-boosting/building-decision-trees.ipynb
```

Read the cells in order. If local paths, dependencies or runtime settings need adjustment for execution, work on a separate copy of the notebook; keep the original export intact.

## Repository structure

The structure below follows the standardized project files. Each version folder keeps the original notebook filename unchanged.

```text
building-decision-trees/
├── README.md
├── project-report.pdf
├── project-infographic.png
├── v01-categorical-decision-stump/
│   ├── building-decision-trees.ipynb
│   ├── version-report.pdf
│   └── version-infographic.png
├── ...
└── v05-simple-gradient-boosting/
    ├── building-decision-trees.ipynb
    ├── version-report.pdf
    └── version-infographic.png
```

## Documentation

- [Project report](project-report.pdf) - technical explanation, evidence and interpretation.
- [Project infographic](project-infographic.png) - visual overview of the series.
- Version-specific reports and infographics are linked individually in the version guide.
- Reports and figures interpret the original saved outputs. Cell references use one-based notebook positions, including Markdown cells. The local export is the exact archived version; the Kaggle series link may show a newer revision.

## Limitations

- Exhaustive midpoint search and simple recursive stopping prioritize clarity rather than computational efficiency.
- Categorical splits use equality, not arbitrary category subsets; native missing routing is illustrated for numerical splits.
- The final ensemble uses squared-error residuals for a binary target, not logistic boosting.
- Thresholded continuous scores are not calibrated probabilities; no independent performance estimate is established by the saved submission preview.

## Project status

The original five-version roadmap concludes at V05 with a simple residual-tree boosting ensemble. The supplied Kaggle notebook exports are preserved byte-for-byte; code, metadata and outputs have not been edited or rerun.

## Related projects

- [Building MorphTree (educational series)](https://www.kaggle.com/code/lucalullo/building-morphtree)

## License

This project is licensed under the [MIT License](LICENSE). Third-party datasets, models and dependencies remain subject to their own terms.

## Author

Created by [Luca Lullo](https://github.com/lucalullo).

[Portfolio](https://www.lucalullo.dev/) · [Kaggle](https://www.kaggle.com/lucalullo) · [GitHub](https://github.com/lucalullo)
