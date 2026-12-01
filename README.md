# GitHub Issue Classification: Bug, Feature or Question?

An end-to-end NLP pipeline that classifies GitHub issues as **bugs, feature requests or questions** from their title and body text. Data is stored and profiled in MongoDB Atlas, explored with PySpark, cleaned with NLTK, and modelled with scikit-learn and BERT.

Built as a team project for ADSC 3910 (Integrated Practice) at Thompson Rivers University, Fall 2024, by **Raunaq Dev, Shivani Tyagi and Himanshu Borse**.

![Precision and recall by class](assets/precision_recall_by_class.svg)

## Key findings

- **72.6% accuracy** for TF-IDF + logistic regression on 29,937 held-out issues (80/20 split).
- **The model finds bugs and features reliably but misses most questions.** Recall was 78% for bugs, 78% for feature requests and 17% for questions.
- **The cause is class imbalance.** Questions make up only 9.4% of the 150,000 labelled issues; feature requests are 46.1% and bugs 44.6%.
- **The model under-predicts questions on new data.** On 29,919 unlabelled test issues it labelled 5.7% as questions, compared with 9.4% in training.
- **A larger model didn't fix it.** A BERT (`bert-base-uncased`) pilot on a 1,000-issue sample reached 69% accuracy with question recall of 14%. This points to rebalancing (class weights or resampling) as the next step.

![Distribution of issues by label](reports/figures/eda/distribution_of_data_points_amongst_output_labels.png)

## Data

The [GitHub Bugs Prediction dataset](https://www.kaggle.com/datasets/anmolkumar/github-bugs-prediction/data) from MachineHack/Kaggle, loaded into three MongoDB Atlas collections:

| Collection | Documents | Fields |
|---|---:|---|
| `embold_train` | 150,000 | title, body, label (0 = bug, 1 = feature, 2 = question) |
| `embold_test` | 30,000 | title, body |
| `embold_train_extra` | 300,000 | title, body, label |

Data-quality checks were written as MongoDB aggregation pipelines. They found 251 duplicate titles ("add unit tests" appears 15 times), no duplicate bodies and no nulls. Title length averages 45 characters, and body length averages 558.

## Pipeline

1. **Exploration** (`notebooks/data_eda_using_mongodb_pyspark.ipynb`, `scripts/eda.py`): MongoDB queries feed PySpark, tested on Databricks and locally. It covers label distribution, word counts by label, word clouds, top n-grams and the most common terms per class.
2. **Preprocessing** (`notebooks/data_preprocessing.ipynb`, `scripts/preprocessing.py`): merges title and body, then removes HTML, URLs, emoji, punctuation, `\r` noise and stop words. Text is tokenized, stemmed and lemmatized.
3. **Training** (`notebooks/training_model.ipynb`, `scripts/modeling/train.py`): TF-IDF and bag-of-words features with logistic regression. The `naive_bayes/` and `random_forest/` folders hold alternative training scripts.
4. **Prediction** (`scripts/modeling/predict.py`): loads the saved model and vectorizer from `models/` and writes `data/predictions_embold_test.csv`.
5. **BERT pilot** (`bert_model.ipynb`): fine-tunes `bert-base-uncased` for 5 epochs on a 1,000-issue sample.

## Results

| Model | Evaluation set | Accuracy | Macro F1 |
|---|---|---:|---:|
| TF-IDF + logistic regression | 29,937 held-out issues | 72.6% | 0.59 |
| BERT (`bert-base-uncased`), pilot | 200 issues from a 1,000-issue sample | 69.0% | 0.55 |

Per-class results for logistic regression:

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| Bug | 0.73 | 0.78 | 0.76 | 13,205 |
| Feature | 0.73 | 0.78 | 0.76 | 13,910 |
| Question | 0.56 | 0.17 | 0.27 | 2,822 |

<p>
<img src="reports/figures/eda/common_terms_bug.png" width="49%" alt="Most common terms in bug reports">
<img src="reports/figures/eda/wordcloud_bug.png" width="49%" alt="Word cloud for bug reports">
</p>

## Repository structure

```
├── notebooks/
│   ├── data_eda.ipynb                         # first look at the dataset and schema
│   ├── data_eda_using_mongodb_pyspark.ipynb   # MongoDB + PySpark EDA
│   ├── data_preprocessing.ipynb               # text cleaning and lemmatization
│   └── training_model.ipynb                   # TF-IDF + logistic regression
├── scripts/
│   ├── eda.py                                 # CLI version of the EDA notebook
│   ├── preprocessing.py                       # CLI cleaning pipeline
│   ├── nltk_data_dowloader.py                 # downloads NLTK resources
│   └── modeling/
│       ├── train.py, predict.py               # logistic regression (Typer / argparse CLIs)
│       ├── naive_bayes/train.py
│       └── random_forest/train.py
├── models/                                    # saved models and vectorizers (.pkl)
├── data/processed/, data/predictions_embold_test.csv
├── reports/project_proposal.md, reports/figures/eda/
├── bert_model.ipynb
├── group2_env.yml, requirements.txt
└── TEAMWORK_CONTRACT.md, CODE_OF_CONDUCT.md
```

## How to run

```bash
git clone https://github.com/raunaqdev/GitHub-bug-prediction.git
cd GitHub-bug-prediction
conda env create -f group2_env.yml
conda activate group2_env
python scripts/nltk_data_dowloader.py
```

The EDA and preprocessing scripts read from MongoDB. They need a JSON file holding `host`, `port`, `username` and `password` for your own Atlas cluster, with the data loaded into a `Group_2` database. `eda.py` takes the file path as an argument. `preprocessing.py` reads `credentials/credentials_mongodb.json`.

```bash
python scripts/eda.py credentials/credentials_mongodb.json --collection embold_train
python scripts/preprocessing.py
python scripts/modeling/train.py data/processed/processed.csv models
python scripts/modeling/predict.py
```

EDA plots are saved to `reports/figures/eda/`, and predictions to `data/predictions_embold_test.csv`.

## Tools

Python, MongoDB Atlas (PyMongo, aggregation pipelines), PySpark, Databricks, NLTK, scikit-learn, Hugging Face Transformers, PyTorch, matplotlib, seaborn, Plotly, Typer

## Team

Raunaq Dev, Shivani Tyagi and Himanshu Borse. See `TEAMWORK_CONTRACT.md` for how we split the work.

Contact: [Raunaq (Ronny) Singh Dev](https://www.linkedin.com/in/ronnysinghdev) · [Portfolio](https://raunaqdev.github.io) · raunaq.dev19@gmail.com
