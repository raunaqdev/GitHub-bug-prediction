# ADSC 3910 Project Proposal : Group 2

## TEAM MEMBERS:
- **Himanshu Borse**
- **Raunaq Dev**
- **Shivani Tyagi**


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


## DATA SCIENCE TECHNIQUES

#### Data Description
This dataset contains GitHub issue data (titles and bodies) and is designed to help predict whether an issue is a bug, feature request, or question. The dataset includes 150,000 labeled entries for training and 30,000 entries for testing, with an additional 300,000 rows provided for extended training.The dataset consists of:

**Data format:** Available in  JSON 

**Number of files/collections:** 3 files

```
Train.json: 150,000 rows x 3 columns
Test.json: 30,000 rows x 2 columns
Train_extra.json: 300,000 rows x 3 columns
```

**Attribute Description:**

```
Title - the title of the GitHub bug, feature, question
Body - the body of the GitHub bug, feature, question
Label - Represents various classes of Labels 
```

Each GitHub issue is labeled as: **Bug (0), Feature (1) & Question (2)**

**Detailed Description of Attributes**

1. **Title:** This is a short text description provided by the user when creating a GitHub issue. It gives a brief summary of the problem or request. For example, "Fix memory leak" or "Add dark mode support." The title is crucial because it often contains key words that indicate the nature of the issue (bug, feature request, or question).

2. **Body:** This is the detailed description of the issue, often containing more technical information, reproduction steps, or additional context. It could include details such as steps to reproduce a bug, suggestions for new features, or questions about how to use a specific feature of the software. For example, a body might read, "The application crashes due to a memory leak after running for 2 hours."

3. **Label:** This is the class assigned to each issue, which indicates whether the issue is a bug, feature request, or question. The labels help classify and categorize the issue for developers and project managers to address.

```
Bug (0): Indicates an issue with the existing functionality of the software, such as crashes or incorrect behavior.

Feature (1): Refers to a request for new functionality or enhancements, like adding a new feature to the software.

Question (2): Represents a user inquiry or clarification regarding the software, such as installation problems or how to use a particular feature.
```

**Example:**

Title: "Fix crash on startup"

Body: "When I try to start the application, it crashes immediately. I am using version 2.0 on Windows 10."

Label: 0 (Bug)

In this example, the title provides a concise summary of the issue or a crash on startup, while the body contains more detailed information (operating system and version details), and the label indicates that it's a bug.

**Small sample of data:**

| Title             | Body                                             | Label |
|-------------------|--------------------------------------------------|-------|
| Fix memory leak | The application crashes due to a memory leak.  | 0     |
| y-zoom piano roll   | a y-zoom on the piano roll would be useful. | 1     |
| How to install? | I am facing issues with installation process.  | 2     |

**For using this data we will be utilizing MONGODB as our source cluster of data extraction using python code.**

### CLASS DISTRIBUTION DETAILS

The dataset used for this project comprises GitHub issues labeled into three categories: **Bug**, **Feature**, and **Question**. Below is the breakdown of the distribution:

- **Percentage of issues labeled as Bug**: 44.55%
- **Percentage of issues labeled as Feature**: 46.07%
- **Percentage of issues labeled as Question**: 9.38%

#### Key Observations:

1. **Dataset Composition**: The dataset predominantly consists of **Bug** and **Feature** categories, making up approximately 90% of the data. This can be useful when fine-tuning models as the model can become highly accurate at identifying bugs and features but may require more attention to balance the smaller proportion of **Question** data.
   
2. **Duplicate Titles**: A few duplicates have been observed in the **Title** field, but these duplicates are considered insignificant in the context of this project.

3. **Commands, Markups, and Code Syntax**: The **Title** and **Body** of the GitHub issues contain a significant amount of commands, markup elements, and code snippets. This can impact preprocessing techniques, as special attention is required to handle this type of textual content effectively, ensuring that the model focuses on meaningful features rather than syntax noise.


### Challenges Related to the Dataset
Some challenges we expect to encounter include:

- Imbalanced Data Distribution: The dataset might have an uneven distribution of issues across bugs, features, and questions, which could bias the model.

- Textual Complexity: GitHub issues can contain complex and varied language, making it difficult to preprocess the data effectively.

- Scalability: Ensuring the model is efficient enough to handle larger datasets without compromising on performance.

### Project Workflow

We will start with text preprocessing, which may include tokenization, stemming, and lemmatization. Although, given the size of the dataset and the limitations of feature engineering, we might also try to use a pre-trained Transformer models like BERT for encoding the text.

**Workflow**:

1. Preprocessing:

```
- Remove special characters, stop words, and punctuation.

- Apply more cleaning if needed.

- Could be exploring BERT to encode the Title and Body.
```

**For data preprocessing we will be utilizing PYSPARK or basic cleaning functions availavle in python.**

2. Modeling:

```
- We will be using basic classification models like Logistic Regression as a baseline using BERT embeddings.

- Possibilty of using more models like Bidirectional LSTM and Transformer-based architectures if the base model does not perform well based on performance and processing time stats.
```
**For creating and training model, we will be utlizing required python packages.**

3. Model Performance Analysis

```
- Accuracy, Precision, Recall, F1-score will be used to measure model performance.
- Visualize the findings by using interactive plots and graph.
```
**For analysis of model performance we will be utlizing required python packages such as sklearn.metrics, matplotlib and seaborn.**

### Success Criteria:

```
1. A baseline model with an accuracy of at least 70% on the validation set.

2. An optimized BERT model achieving optimal performance.

3. Better understanding of advanced NLP techniques which will improve our ability to implement state-of-the-art models both individually and as a group, preparing us for real-world data science challenges.
```


## TIMELINE

| Week   | Date            | Milestone                                               |
|--------|-----------------|---------------------------------------------------------|
| Week 1 | Oct 7 - Oct 13   | Data exploration, preprocessing, and baseline model setup |
| Week 2 | Oct 14 - Oct 20  | Implement NLP models                                    |
| Week 3 | Oct 21 - Oct 27  | Tweaking models and optimizing hyperparameters         |
| Week 4 | Oct 28 - Nov 3   | Model performance analysis and initial evaluation      |
| Week 5 | Nov 4 - Nov 10   | Final model evaluation and performance benchmarks      |
| Week 6 | Nov 11 - Nov 17  | Code analysis and report writing                       |
| Week 7 | Nov 18 - Nov 20  | Final report submission and project presentation       |

## REFERENCES

1. Devlin, J., Chang, M., Lee, K., & Toutanova, K. (2018). BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding. arXiv preprint arXiv:1810.04805.
 2. Siddiq, M., & Santos, J. S. (2022). BERT-Based GitHub Issue Report Classification. In *2022 IEEE/ACM 1st International Workshop on Natural Language-Based Software Engineering (NLBSE)* (pp. 33-36). IEEE. https://doi.org/10.1145/3528588.3528660

3. MongoDB and Python Integration Documentation: https://pymongo.readthedocs.io/en/stable/

4. Text Preprocessing : For tokenization, stop-word removal, stemming, and lemmatization. Documentation: https://www.nltk.org/, https://spacy.io/

5. BERT (Bidirectional Encoder Representations from Transformers): 
Documentation: https://huggingface.co/transformers/model_doc/bert.html

6. PySpark: Documentation: https://spark.apache.org/docs/latest/api/python/


7. scikit-learn Documentation: https://scikit-learn.org/stable/

8. TensorFlow/Keras Documentation: https://www.tensorflow.org/

9. Hugging Face Transformers Documentation: https://huggingface.co/transformers/

10. scikit-learn.metrics Documentation: https://scikit-learn.org/stable/modules/classes.html#module-sklearn.metrics

11. Matplotlib Documentation: https://matplotlib.org/
12. Seaborn Documentation: https://seaborn.pydata.org/
