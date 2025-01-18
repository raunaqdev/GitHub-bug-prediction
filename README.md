# ADSC 3910 Project - GROUP 2

## Project Overview

Welcome to the repository for Group 2's Project in **ADSC 3910**. This repository will serve as the central hub for our project development, collaboration, and code management. 

## Table of Contents

1. [Project Overview](#project-overview)
2. [Introduction](#introduction)
3. [Directory Structure](#directory-structure)
4. [Getting Started](#getting-started)
5. [Usage](#usage)

## PROJECT TITLE : <I>GitHub Bug Prediction Project Proposal</I>

### INTRODUCTION

As the volume of data created by open-source platforms such as GitHub, is increasing. Data such as bugs, features, questions are important part of Github's user interface and engagement. This proposal aims to predict GitHub issues using the <b>GitHub Bug Prediction Dataset</b>, which contains the titles and body texts of issues classified as bugs, features, or inquiries. This dataset is available through MachineHack's hackathon platform OR at Kaggle : [Link to Github Bug Prediction Data](https://www.kaggle.com/datasets/anmolkumar/github-bugs-prediction/data). 

<b>Problem Statement:</b> This project addresses the need for classification of these issues, which is important for streamlining project management, improving response times, and increasing community engagement for any organization or group of contributors using **GITHUB**.


<b> How it can help</b> : The need for the classification is because it helps developers in organizing work and addressing issues based on the type they are, allowing them to focus on critical bugs, create features as needed, and effectively respond to user concerns.


**The objectives of this project are:**

1. **Efficient Text Preprocessing to understand the intent of the issue description:** Using Natural Language Processing (NLP) techniques to process the text data and understand intent of the issues description.

2. **Predict Issue Category :** Train and deploy a machine learning model that will be capable of predicting the category of GitHub issues based on given titles and descriptions.

3. **Improving Model Performance**: We will be exploring scalable solutions to streamline the trained model for optimal solution, which can be integrated and is resource-friendly. 

**The final data product will include:**

1. A data pipeline for preprocessing and managing the data.
2. A classification model that predicts whether an issue is a bug, feature, or question.
3. Performace Analysis to show models performance and key insights of predicted and trained data.

## Directory Structure

The project directory is created using [Cookiecutter Data Science](https://cookiecutter-data-science.drivendata.org/) template as a guide.

```
adsc3910-project-group-2/ 
    └── group2_env.yml # Environment Yml file for the project. 
    └── .gitignore # Files and directories to ignore in Git. 
    └── CODE_OF_CONDUCT.md # Guidelines for contributing to the project.  
    └── README.md # This file. 
    └── requirements.txt # List of Python dependencies for the project. 
    └── TEAMWORK_CONTRACT.md # Document outlining team collaboration agreements. 
    └── data/ # Directory for data files. 
        ├── images/ # Screenshoots added to readme are saved here
        ├── external/ # External datasets (e.g., from other sources).
        ├── interim/ # Intermediate data files.
        ├── processed/ # Processed data files. 
            └── processed.csv # Final processed data output.
        └── raw/ # Raw data files. 
    └── docs/ # Documentation files for the project.
        └── docs/ # Additional documentation files.
            ├── getting-started.md # Getting started guide for users.
    └── scripts/ # Main scripts for bug prediction functionalities.
        ├── eda.py # Exploratory Data Analysis scripts.
        ├── features.py # Feature engineering scripts.
        ├── preprocessing.py # Data preprocessing functions.
        ├── init.py # Package initialization file.
        └── modeling/ # Directory for modeling scripts.
            ├── predict.py # Script for making predictions.
            ├── train.py # Script for training models. 
            └── init.py # Package initialization file for modeling.
    └── models/ # Directory for storing trained models.
    └── notebooks/ # Jupyter notebooks for analysis and experimentation. 
        ├── data_eda.ipynb # Notebook for exploratory data analysis on the dataset submitted for prior assignment.
        ├── data_eda_using_mongodb_pyspark.ipynb # EDA using MongoDB and PySpark. 
        ├── data_preprocessing.ipynb # Notebook for data preprocessing steps.
        ├── training_model.ipynb # Notebook for Training Model steps.
    └── reports/ # Reports generated for the project. 
        ├── project_proposal.md # Project proposal document. 
        ├── project_proposal.pdf # PDF version of the project proposal. 
        └── figures/ # Directory for figures and plots used in reports. 
            └── eda/ # All plots after running eda.py are stored here
```


## Getting Started
##Cloning the Working Environment

To get started with this project, please follow the following instructions in order to setup:

**1. Clone the repo using git clone command on your terminal**


```
>> git clone https://github.com/yourusername/adsc3910-project-group-2.git
>> cd adsc3910-project-group-2/
```

**2. Create and Activate the Conda Environment**

We can set up the environment using the provided YAML file ```group2_env.yml```  

```bash
conda env create -f group2_env.yml
conda activate group2_env
```

**3. Run the NLTK Data Download Script**

After activating the environment, run the ```scripts\nltk
_data_downloader.py``` to download all NLTK data 

```bash
>> python "scripts\nltk_data_downloader.py"
```


## Usage

### 1. How to run Notebooks

Browse to the ```notebooks\``` folder, there are in total three notebooks:

**A.** ```notebooks\data_eda_using_mongodb_pyspark.ipynb``` : This notebook demonstrates the meaningful application of MongoDB's query language for data analysis. We'll utilize various MongoDB operators to clean and transform data before it’s analyzed in PySpark. 

We have tested this script on Databrick Pyspark and then on our local system using Jupyter notebook.


**STEP 1 :** To test the notebook, go to ```notebooks\data_eda_using_mongodb_pyspark.ipynb``` using your code editing platforms like **pycharm** or **visual studio code** or **jupyter notebook**

**STEP 2 :** Select the existing environment "group2_env" for kernel selection.

**STEP 3 :** Run each cell to see the what are the functions doing!

---

**B.** ```notebooks\data_preprocessing.ipynb``` : This notebook outlines the preprocessing steps necessary to clean and prepare the text data from our MongoDB collection for further analysis and modeling. We will focus on the 'body' field, addressing various forms of redundant data such as HTML tags, URLs, emojis, stopwords, and punctuations.

**STEP 1 :** To test the notebook, go to ```notebooks\data_preprocessing.ipynb``` using your code editing platforms like **pycharm** or **visual studio code** or **jupyter notebook**

**STEP 2 :** Select the existing environment "group2_env" as kernel selection. As we did for notebook mentioned in *A* point above.

**STEP 3 :** Run each cell to see the what are the functions doing!

Some of the observations are as follows, after cleaning and pre-processing steps:

---

**C.** ```notebooks\data_eda.ipynb``` : This notebook outlines the very first assessment that was performed on data as a part of the very first assignment.

**STEP 1 :** To test the notebook, go to ```notebooks\data_eda.ipynb``` using your code editing platforms like **pycharm** or **visual studio code** or **jupyter notebook**

**STEP 2 :** Select the existing environment "group2_env" as kernel selection. As we did for notebook mentioned in *A* & *B* point above.

**STEP 3 :** Run each cell to see the what are the functions doing!

Some observations of the notebook includes basic structure and information about data features and some sample of the dataset.

```
Database Schema Description:
=============================
Title: The title of the GitHub bug, feature, or question.
Body: The detailed description or content of the GitHub issue.
Label: Represents various classes of labels associated with the GitHub issue.
```
---

### 2. How to run python scripts

**A. EDA Script :**  ```scripts\eda.py``` is all about data analysis that was done in the notebook ```notebooks\data_eda_using_mongodb_pyspark.ipynb```.

To run the eda via terminal, use the following code:


```bash
>> python "scripts\eda.py" "credentials\guest_credentials_mongodb.json" --collection="embold_train"
```

**All the plots that are going to popup during the eda, will also be saved in ```reports\figures\eda\```.**

At 7th point of eda output, a plot will pop up showing the ```"Distribution of Data Points Amongst Output Labels"``` 

Note : *Please close the graph so that the eda code could proceed! Generating word cloud might take a while please wait till the pop-up.*

Similarly at the rest of the functions, you could be getting plots and graphs pop-up.Please close them to proceed.

---

**B. Pre-processing Script :**  ```scripts\preprocessing.py``` this script handles data preprocessing tasks that were IN ```notebooks\data_preprocessing.ipynb```. It automates data loading, cleaning, tokenization, stemming, lemmatization, and storage, making it ready for analysis or modeling.

To run the preprocessing via terminal, use the following code:

```bash
>> python "scripts\preprocessing.py" "credentials\guest_credentials_mongodb.json" --collection="embold_train"
```
---

**C. Training Script :**  ```scripts\modeling\train.py``` this script handles data preprocessing tasks that were IN ```notebooks\training_model.ipynb```. 

To run the training file via terminal, use the following code:

```bash
>> python "scripts/modeling/train.py" "data/processed/processed.csv" "models"
```
After the training script, there will be model file saved at ```models\logistic_regression_model.pkl``` & vector file as well at ```models\count_vectorizer.pkl```

---

**D. Prediction Script:** ```scripts\modeling\predict.py```
This script handles the prediction tasks that were originally in the notebooks\predict_model.ipynb.

To run the prediction file via terminal, use the following code:

```
>> python "scripts/modeling/predict.py" 
```
The output will be a predictions file saved at ```data/predictions_embold_test.csv```. This file will contain the predicted values for each entry in the test data.


```bash
(group2_env) C:\Users\shiva\Desktop\TRU\FALL 2024\ADSC 3910 Integrated Practice 2\GithubRepos\adsc3910-project-group-2>python "scripts\modeling\predict.py"
Processed data already exists at data/processed/processed_embold_test.csv. Skipping preprocessing.
Warning: Missing values found in 'lemmatized_text'. Dropping rows with missing values.
Predictions saved to data/predictions_embold_test.csv

(group2_env) C:\Users\shiva\Desktop\TRU\FALL 2024\ADSC 3910 Integrated Practice 2\GithubRepos\adsc3910-project-group-2>
```

---
