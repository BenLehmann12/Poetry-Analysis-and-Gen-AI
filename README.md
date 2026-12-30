# Poetry Analysis with Python

Exploring themes, sentiment and style in about 13,700 poems from a Poetry Foundation dataset, using NLP, statistics and machine learning.

## Contents

| File | What it does |
|---|---|
| `poetry_nlp_clustering.ipynb` | Data exploration, sentiment, tag prediction and clustering |
| `poetry_deep_nlp.ipynb` | Topics, grammar and style, rhyme, emotional arcs, word associations, similar poems |
| `poetry_models.ipynb` | Statistical tests, regression and model comparison |
| `poetry_analysis.py` | Command-line version of the core analysis |
| `poem_generator.py` | Fine-tunes GPT-2 to write poems from tags |
| `poet_years_template.csv` | Fill in poet birth years to study trends over time |

## Data

The dataset is **not included** in this repository, as many of the poems are likely under copyright. Place your copy, named `PoetryFoundationData.csv`, in the project folder. It needs the columns `Title`, `Poem`, `Poet` and `Tags`.

After removing empty and duplicate poems there are 13,743 poems, 3,100 poets and 129 tags.

## Setup

```bash
conda create -n poetry python=3.11 -y
conda activate poetry
pip install pandas scikit-learn matplotlib scipy statsmodels nltk vaderSentiment notebook
```

For the generator, also run `pip install torch transformers accelerate`.

The notebooks can also be run in Google Colab: upload a notebook, choose **Runtime → Run all**, and provide the CSV when asked.

## Usage

```bash
jupyter notebook
python poetry_analysis.py PoetryFoundationData.csv
python poem_generator.py train PoetryFoundationData.csv   # GPU advised
python poem_generator.py write "Nature, Love"
```

## Results

ROC AUC for predicting a tag, with 3-fold cross-validation that keeps each poet in one fold:

| Tag | Logistic regression | Linear SVM | Random forest | Naive Bayes |
|---|---|---|---|---|
| Love | 0.82 | 0.80 | 0.77 | 0.63 |
| Nature | 0.80 | 0.78 | 0.77 | 0.76 |
| Death | 0.81 | 0.79 | 0.78 | 0.51 |
| Religion | 0.82 | 0.81 | 0.80 | 0.62 |

- Love and Religion tags are associated with more positive sentiment, and Death with more negative, but the regression explains only 2% of the variation.
- First-person wording and sentiment show medium-sized differences between the Love, Nature, Death and Religion themes.

## Limitations

- VADER was designed for social media text, so sentiment scores for poetry are approximate.
- Clusters are weakly separated (silhouette below 0.02).
- The dataset has no dates. Trend charts need a `poet_years.csv` file (`Poet,birth_year`), and no trend results are reported here.
- Rhyme detection uses US English pronunciations.
- The poem generator has not yet been tested with a full training run. Generated text may repeat lines from the training poems.



https://github.com/user-attachments/assets/2d95292f-d7fe-47f4-a8c0-2b26b77cd77c




