import pandas as pd
import numpy as np
import re
import string
import emoji
import matplotlib.pyplot as plt
from pymongo import MongoClient
from nltk.corpus import stopwords
from nltk import word_tokenize
from nltk.probability import FreqDist
from nltk.stem import WordNetLemmatizer, PorterStemmer
from tqdm import tqdm
from bs4 import BeautifulSoup
from wordcloud import WordCloud, STOPWORDS
import plotly.express as px
import json
import urllib.parse
import warnings

# Ignore all warnings
warnings.filterwarnings("ignore")

class DataProcessor:
    """
    A class to handle MongoDB data retrieval, text cleaning, tokenization, stemming,
    lemmatization, and visualization for text data processing and analysis.
    """
    def __init__(self, credentials_path, db_name, collection_name):
        """
        Initializes the DataProcessor class by establishing a connection to the MongoDB database.

        Parameters:
            credentials_path (str): Path to the MongoDB credentials JSON file.
            db_name (str): Name of the MongoDB database.
            collection_name (str): Name of the collection in MongoDB.
        """
        print("Initializing DataProcessor...")
        self.db = self.get_mongo_connection(credentials_path, db_name)
        self.collection = self.db[collection_name]
        self.data = self.load_data()
        print("Data loaded from MongoDB.")

    def get_mongo_connection(self, credentials_path, db_name):
        """
        Establishes and returns a MongoDB client connection.

        Parameters:
            credentials_path (str): Path to the MongoDB credentials JSON file.
            db_name (str): Name of the MongoDB database.

        Returns:
            MongoClient: MongoDB client for the specified database.
        """
        with open(credentials_path) as f:
            login = json.load(f)
        username = login['username']
        password = urllib.parse.quote(login['password'])
        host = login['host']
        url = f"mongodb+srv://{username}:{password}@{host}/?retryWrites=true&w=majority"
        client = MongoClient(url)
        return client[db_name]

    def load_data(self):
        """
        Loads data from the MongoDB collection into a DataFrame and removes the '_id' column if present.

        Returns:
            pd.DataFrame: DataFrame containing the loaded data.
        """
        data = list(self.collection.find())
        df = pd.DataFrame(data)
        if '_id' in df.columns:
            df = df.drop(columns=['_id'])
        return df

    def text_cleaning(self, col, clean_col):
        """
        Cleans text data by performing various preprocessing steps such as removing contractions, URLs,
        HTML tags, emojis, punctuations, numbers, single characters, redundant whitespaces, stopwords,
        excessively long tokens, and converting text to lowercase.

        Parameters:
            col (str): Name of the column containing raw text data.
            clean_col (str): Name of the column where cleaned text data will be stored.
        """
        print("Starting text cleaning...")

        def remove_contractions(data):
            contractions = {
                "he's": "he is", "there's": "there is", "We're": "We are", "That's": "That is",
                "won't": "will not", "they're": "they are", "Can't": "Cannot", "wasn't": "was not",
                "don't": "do not", "aren't": "are not", "isn't": "is not", "What's": "What is",
                "haven't": "have not", "hasn't": "has not", "I'm": "I am", "Let's": "Let us"
            }
            for contraction, expansion in contractions.items():
                data = re.sub(rf"{contraction}", expansion, data)
            return data

        def remove_urls(data):
            return re.sub(r"http\S+|www\.\S+", "", data)

        def remove_noisy_char(data):
            return data.replace("\\r", "").strip()

        def remove_HTML_tags(data):
            soup = BeautifulSoup(data, 'html.parser')
            return soup.get_text()

        def remove_emojis(data):
            emoji_clean = re.compile("[" u"\U0001F600-\U0001F64F" u"\U0001F300-\U0001F5FF" u"\U0001F680-\U0001F6FF" u"\U0001F1E0-\U0001F1FF" "]+", flags=re.UNICODE)
            return emoji_clean.sub(r"", data)

        def remove_punctuations(data):
            return re.sub(r"[^\w\s]", " ", data)

        def remove_numerics(data):
            return re.sub(r"\b\d+\b", "", data)

        def remove_single_chars(data):
            return re.sub(r"\b[a-zA-Z]\b", "", data)

        def remove_redundant_whiteSpaces(data):
            return re.sub(r"\s+", " ", data).strip()

        def convert_to_lowercase(data):
            return data.lower()

        def remove_stopwords(data):
            return ' '.join([word for word in data.split() if word.lower() not in STOPWORDS or word.lower() == 'not'])

        def remove_long_length_tokens(data):
            return ' '.join([word for word in data.split() if len(word) <= 30])

        # Apply each cleaning function and print progress
        self.data[clean_col] = self.data[col].apply(remove_contractions)
        print("Contractions removed.")
        self.data[clean_col] = self.data[clean_col].apply(remove_urls)
        print("URLs removed.")
        self.data[clean_col] = self.data[clean_col].apply(remove_noisy_char)
        print("Noisy characters removed.")
        self.data[clean_col] = self.data[clean_col].apply(remove_HTML_tags)
        print("HTML tags removed.")
        self.data[clean_col] = self.data[clean_col].apply(remove_emojis)
        print("Emojis removed.")
        self.data[clean_col] = self.data[clean_col].apply(remove_punctuations)
        print("Punctuations removed.")
        self.data[clean_col] = self.data[clean_col].apply(remove_numerics)
        print("Numerics removed.")
        self.data[clean_col] = self.data[clean_col].apply(remove_single_chars)
        print("Single characters removed.")
        self.data[clean_col] = self.data[clean_col].apply(remove_redundant_whiteSpaces)
        print("Redundant whitespaces removed.")
        self.data[clean_col] = self.data[clean_col].apply(convert_to_lowercase)
        print("Text converted to lowercase.")
        self.data[clean_col] = self.data[clean_col].apply(remove_stopwords)
        print("Stopwords removed.")
        self.data[clean_col] = self.data[clean_col].apply(remove_long_length_tokens)
        print("Long tokens removed.")
        print("Text cleaning complete.")

    def tokenize_text(self, col, tokenized_col):
        """
        Tokenizes the cleaned text data and stores it as lists of tokens.

        Parameters:
            col (str): Name of the column containing cleaned text data.
            tokenized_col (str): Name of the column where tokenized text data will be stored.
        """
        print("Tokenizing text...")
        self.data[tokenized_col] = self.data[col].apply(word_tokenize)
        print("Tokenization complete.")

    def stem_text(self, tokenized_col, stemmed_col):
        """
        Stems each token in the tokenized text data and stores the stemmed tokens.

        Parameters:
            tokenized_col (str): Column containing tokenized text data.
            stemmed_col (str): Column where stemmed text data will be stored.
        """
        print("Stemming text...")
        stemmer = PorterStemmer()
        self.data[stemmed_col] = self.data[tokenized_col].apply(lambda tokens: ' '.join(stemmer.stem(token) for token in tokens))
        print("Stemming complete.")

    def lemmatize_text(self, col, lemmatized_col):
        """
        Lemmatizes the cleaned text data and stores the lemmatized text.

        Parameters:
            col (str): Column containing cleaned text data.
            lemmatized_col (str): Column where lemmatized text data will be stored.
        """
        print("Lemmatizing text...")
        lemmatizer = WordNetLemmatizer()
        self.data[lemmatized_col] = self.data[col].apply(lambda x: ' '.join(lemmatizer.lemmatize(word) for word in x.split()))
        print("Lemmatization complete.")

    def save_data(self, output_path):
        """
        Saves the processed DataFrame to a CSV file.

        Parameters:
            output_path (str): Path to save the processed data.
        """
        self.data.to_csv(output_path, index=False)
        print(f"Data saved to {output_path}")

if __name__ == "__main__":
    # Initialize the data processor
    processor = DataProcessor('credentials/credentials_mongodb.json', 'Group_2', 'embold_train')

    # Perform text cleaning
    processor.text_cleaning('body', 'cleaned_body')

    # Tokenize cleaned text
    processor.tokenize_text('cleaned_body', 'tokenized_text')

    # Stem tokenized text
    processor.stem_text('tokenized_text', 'stemmed_text')

    # Lemmatize text
    processor.lemmatize_text('cleaned_body', 'lemmatized_text')

    # Save the processed data to a CSV file
    processor.save_data("data/processed/processed.csv")

    print("Data preprocessing complete. Processed data saved to 'data/processed/processed.csv'.")
