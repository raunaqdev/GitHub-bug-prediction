"""
    The eda.py script contains a class for analyzing MongoDB collections related to data quality, text statistics, and label distribution.
"""
import os
from pymongo import MongoClient
import json
import urllib.parse
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from wordcloud import WordCloud, STOPWORDS
from sklearn.feature_extraction.text import CountVectorizer
import pandas as pd
from tqdm import tqdm

class MongoDBDataAnalyzer:
    def __init__(self, credentials_path):
        """
        Initializes the MongoDBDataAnalyzer object by establishing a connection to the MongoDB database.

        Parameters:
        credentials_path (str): Path to the JSON file containing MongoDB credentials (username, password, host).
        """
        self.db = self.get_mongo_connection(credentials_path)

    def get_mongo_connection(self, credentials_path):
        """
        Establishes a connection to the MongoDB database using credentials from a JSON file.

        Parameters:
        credentials_path (str): Path to the credentials JSON file.

        Returns:
        db: MongoDB database object.
        """
        with open(credentials_path) as f:
            login = json.load(f)

        username = login['username']
        password = urllib.parse.quote(login['password'])
        host = login['host']
        url = f"mongodb+srv://{username}:{password}@{host}/?retryWrites=true&w=majority"

        client = MongoClient(url)
        db = client['Group_2']
        db.list_collection_names()
        return db

    def list_collections(self):
        """
        Lists all the collections in the MongoDB database.

        Returns:
        list: List of collection names.
        """
        return self.db.list_collection_names()

    def get_collection_document_count(self):
        """
        Gets the document count for each collection in the MongoDB database.

        Returns:
        dict: A dictionary with collection names as keys and document counts as values.
        """
        document_counts = {}
        collections = self.db.list_collection_names()
        
        for collection_name in collections:
            collection = self.db[collection_name]
            document_count = collection.count_documents({})
            document_counts[collection_name] = document_count

        return document_counts

    def get_sample_document(self, collection_name):
        """
        Retrieves a sample document from a specified collection.

        Parameters:
        collection_name (str): Name of the collection.

        Returns:
        dict: A sample document from the collection.
        """
        collection = self.db[collection_name]
        return collection.find_one()

    def get_collection_shape(self, collection_name):
        """
        Gets the shape (number of data points, features) of a specified collection.

        Parameters:
        collection_name (str): Name of the collection.

        Returns:
        tuple: Number of data points, number of features, and list of feature names.
        """
        collection = self.db[collection_name]
        sample_document = collection.find_one()

        if not sample_document:
            return (0, 0, [])

        num_data_points = collection.count_documents({})
        feature_names = list(sample_document.keys())
        num_features = len(feature_names)

        return num_data_points, num_features, feature_names

    def check_multiple_collection_shapes(self, collection_names):
        """
        Checks the shape (number of data points, features) for multiple collections.

        Parameters:
        collection_names (list): List of collection names to check.

        Returns:
        dict: A dictionary with collection names as keys and shape (number of data points, features) as values.
        """
        shapes = {}
        for collection_name in collection_names:
            num_data_points, num_features, feature_names = self.get_collection_shape(collection_name)
            shapes[collection_name] = (num_data_points, num_features, feature_names)
        return shapes

    def get_non_numeric_stats(self, collection_name):
        """
        Computes non-numeric statistics (e.g., title and body length, label distribution) for a collection.

        Parameters:
        collection_name (str): Name of the collection.

        Returns:
        dict: Dictionary containing various statistics for the collection.
        """
        collection = self.db[collection_name]
        stats = {}

        stats['total_documents'] = collection.count_documents({})

        unique_title_count = len(collection.distinct("title"))
        unique_label_count = len(collection.distinct("label"))
        stats['unique_counts'] = {
            "title": unique_title_count,
            "label": unique_label_count
        }

        pipeline_text_stats = [
            {"$project": {
                "title_length": {"$strLenCP": "$title"},
                "body_length": {"$strLenCP": "$body"}
            }},
            {"$group": {
                "_id": None,
                "avg_title_length": {"$avg": "$title_length"},
                "min_title_length": {"$min": "$title_length"},
                "max_title_length": {"$max": "$title_length"},
                "avg_body_length": {"$avg": "$body_length"},
                "min_body_length": {"$min": "$body_length"},
                "max_body_length": {"$max": "$body_length"}
            }}
        ]
        text_stats = list(collection.aggregate(pipeline_text_stats))
        if text_stats:
            stats['text_lengths'] = text_stats[0]

        pipeline_label_dist = [
            {"$group": {"_id": "$label", "count": {"$sum": 1}}},
            {"$sort": {"count": -1}}
        ]
        stats['label_distribution'] = list(collection.aggregate(pipeline_label_dist))

        return stats

    def analyze_data_quality(self, collection_name):
        """
        Analyzes the data quality of a collection, checking for duplicate titles, most repeated titles, and null values.

        Parameters:
        collection_name (str): Name of the collection.

        Returns:
        dict: Dictionary containing data quality analysis results.
        """
        collection = self.db[collection_name]

        duplicate_titles = list(collection.aggregate([
            {"$group": {"_id": "$title", "count": {"$sum": 1}}},
            {"$match": {"count": {"$gt": 1}}}
        ]))
        duplicate_titles_count = len(duplicate_titles)

        most_repeated_title = list(collection.aggregate([
            {"$group": {"_id": "$title", "count": {"$sum": 1}}},
            {"$sort": {"count": -1}},
            {"$limit": 1}
        ]))

        unique_body_set = set()
        cursor = collection.find({}, {"body": 1})
        for doc in cursor:
            unique_body_set.add(doc['body'])
        unique_body_count = len(unique_body_set)

        null_count = collection.count_documents({"$or": [{"title": None}, {"body": None}, {"label": None}]})

        results = {
            "duplicate_titles_count": duplicate_titles_count,
            "most_repeated_title": most_repeated_title[0] if most_repeated_title else None,
            "unique_body_count": unique_body_count,
            "null_count": null_count
        }

        return results

    def combine_title_and_body(self, collection_name):
        """
        Combines the title and body fields into a new field called 'title_body'.

        Parameters:
        collection_name (str): Name of the collection.
        """
        collection = self.db[collection_name]
        collection.update_many(
            {},
            [{'$set': {'title_body': {'$concat': ['$title', ' ', '$body']}}}]
        )

    def calculate_label_distribution(self, collection_name):
        """
        Calculates and plots the distribution of labels within a collection.

        Parameters:
        collection_name (str): Name of the collection.

        Returns:
        dict: Label distribution with counts and percentages for each label.
        """
        collection = self.db[collection_name]
        pipeline = [
            {"$group": {"_id": "$label", "count": {"$sum": 1}}},
            {"$sort": {"_id": 1}}
        ]
        label_counts = list(collection.aggregate(pipeline))

        total_count = sum(item['count'] for item in label_counts)

        labels = [str(item['_id']) for item in label_counts]
        counts = [item['count'] for item in label_counts]
        percentages = [(count / total_count) * 100 for count in counts]

        label_distribution = {}
        for label, count, percentage in zip(labels, counts, percentages):
            label_distribution[label] = {"count": count, "percentage": round(percentage, 2)}

        plt.figure(figsize=(8, 5))
        plt.bar(labels, counts, color='skyblue')
        plt.xlabel("Labels")
        plt.ylabel("Count")
        plt.title("Distribution of Data Points Amongst Output Labels")

        # Save the plot to a file
        output_dir = 'reports/figures/eda/'
        os.makedirs(output_dir, exist_ok=True)
        plot_path = os.path.join(output_dir, f"distribution_of_data_points_amongst_output_labels.png")
        plt.savefig(plot_path, bbox_inches="tight")
        print(f"Plot saved to: {plot_path}")

        # Show the plot
        plt.show()

        return label_distribution

    def analyze_word_count_by_label(self, collection_name):
        """
        Analyzes word count distribution by label within a collection and saves the plot.

        Parameters:
        collection_name (str): Name of the collection.
        """
        collection = self.db[collection_name]
        collection.update_many(
            {"text": {"$exists": True}},
            [{"$set": {"word_count": {"$size": {"$split": ["$text", " "]}}}}]
        )

        missing_word_count = list(collection.find({"text": {"$exists": True}, "word_count": {"$exists": False}}))
        if missing_word_count:
            print("Warning: Some documents are missing 'word_count' after update. Sample missing entries:", missing_word_count[:5])

        label_word_counts = {}
        labels = {0: 'Bug', 1: 'Feature', 2: 'Question'}

        for label_value, label_name in labels.items():
            word_counts = list(collection.find({"label": label_value, "word_count": {"$exists": True}}, {"word_count": 1, "_id": 0}))
            word_count_values = [wc['word_count'] for wc in word_counts]

            if word_count_values:
                min_count = np.min(word_count_values)
                max_count = np.max(word_count_values)
                print(f"The word count for text for {label_name} Data varies between a minimum of {min_count} and maximum of {max_count}")
                label_word_counts[label_name] = word_count_values
            else:
                print(f"No word count data available for label: {label_name}")

        self.plot_count_dist(
            label_word_counts.get('Bug', []),
            label_word_counts.get('Feature', []),
            label_word_counts.get('Question', []),
            title_1="Word Count Distribution for Bug Data",
            title_2="Word Count Distribution for Feature Data",
            title_3="Word Count Distribution for Question Data",
            subtitle="Word Count Distribution Across Different Labels"
        )

    def plot_count_dist(self, count_Bug, count_Feature, count_Question, title_1, title_2, title_3, subtitle):
        """
        Plots the distribution of counts for Bug, Feature, and Question categories as histograms.

        Parameters:
        count_Bug (list): Data for the Bug category.
        count_Feature (list): Data for the Feature category.
        count_Question (list): Data for the Question category.
        title_1 (str): Title for the Bug histogram.
        title_2 (str): Title for the Feature histogram.
        title_3 (str): Title for the Question histogram.
        subtitle (str): Subtitle for the entire figure.
        """
        fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(18, 6))
        sns.histplot(count_Bug, ax=ax1, color='r', kde=True)
        ax1.set_title(title_1)
        sns.histplot(count_Feature, ax=ax2, color='g', kde=True)
        ax2.set_title(title_2)
        sns.histplot(count_Question, ax=ax3, color='b', kde=True)
        ax3.set_title(title_3)
        fig.suptitle(subtitle)

        # Save plots to reports/figures/eda
        output_dir = 'reports/figures/eda/'
        os.makedirs(output_dir, exist_ok=True)
        plot_path = os.path.join(output_dir, f"count_distribution_{subtitle.replace(' ', '_').lower()}.png")
        plt.savefig(plot_path, bbox_inches="tight")
        plt.show()



    def generate_wordcloud(self, collection_name, label_value, label_name):
        """
        Generates and displays a word cloud for the specified label within a collection.

        Parameters:
        collection_name (str): Name of the collection in the database.
        label_value (int): The label value (e.g., 0, 1, 2).
        label_name (str): The name of the label (e.g., 'Bug', 'Feature', 'Question').
        """
        collection = self.db[collection_name]
        documents = list(collection.find({"label": label_value}, {"body": 1, "_id": 0}))
        data = [doc['body'] for doc in documents if 'body' in doc]

        wc = WordCloud(stopwords=STOPWORDS, background_color='black', max_words=10000, min_font_size=6, min_word_length=1)
        wc.generate(' '.join(data))

        # Plot and save word cloud
        plt.figure(figsize=(15, 15))
        plt.title(f'WordCloud for {label_name}', fontsize=24)
        plt.imshow(wc, interpolation='bilinear')
        plt.axis("off")

        # Save plots to reports/figures/eda
        output_dir = 'reports/figures/eda'
        os.makedirs(output_dir, exist_ok=True)
        plot_path = os.path.join(output_dir, f"wordcloud_{label_name.lower()}.png")
        plt.savefig(plot_path, bbox_inches="tight")
        plt.show()

    def plot_ngrams(self, collection_name, label_value, label_name, n=2, top_k=10):
        """
        Plots the top N-grams for a specified label in the collection.

        Parameters:
        collection_name (str): Name of the collection.
        label_value (int): The label value for filtering the documents.
        label_name (str): The name of the label.
        n (int): The n-gram size (default is 2 for bigrams).
        top_k (int): The number of top n-grams to display (default is 10).
        """
        collection = self.db[collection_name]
        documents = list(collection.find({"label": label_value}, {"body": 1, "_id": 0}))
        data = [doc['body'] for doc in documents if 'body' in doc]

        # Use CountVectorizer with the 'sparse' matrix format (avoid converting to dense array)
        vectorizer = CountVectorizer(ngram_range=(n, n), stop_words='english', max_features=10000)
        ngram_counts = vectorizer.fit_transform(data)

        # Get n-grams and their frequencies from the sparse matrix
        ngrams = vectorizer.get_feature_names_out()
        ngram_freq = np.array(ngram_counts.sum(axis=0)).flatten()

        # Create a dictionary of n-gram frequencies
        ngram_freq_dict = dict(zip(ngrams, ngram_freq))

        # Sort and get top_k n-grams
        top_ngrams = sorted(ngram_freq_dict.items(), key=lambda x: x[1], reverse=True)[:top_k]
        ngram_labels, ngram_values = zip(*top_ngrams)

        plt.figure(figsize=(10, 5))
        sns.barplot(x=list(ngram_labels), y=list(ngram_values), color='skyblue')  # Removed palette to avoid warning
        plt.title(f'Top {top_k} {n}-grams for {label_name}')
        plt.xticks(rotation=45)
        plt.xlabel('N-grams')
        plt.ylabel('Frequency')

        # Save the plot
        output_dir = 'reports/figures/eda/'
        os.makedirs(output_dir, exist_ok=True)
        plot_path = os.path.join(output_dir, f"{label_name.lower()}_top_{top_k}_ngrams.png".replace(' ', '_'))
        plt.savefig(plot_path, bbox_inches="tight")
        plt.show()

        print(f"Top {top_k} n-grams plot saved as {plot_path}")


if __name__ == "__main__":
    import argparse

    # Set up command-line argument parsing
    parser = argparse.ArgumentParser(description="Analyze MongoDB Data")
    parser.add_argument("credentials_path", help="Path to the MongoDB credentials JSON file")
    parser.add_argument("--collection", help="Specify a collection name to analyze")
    args = parser.parse_args()

    # Initialize the MongoDBDataAnalyzer with the provided credentials
    analyzer = MongoDBDataAnalyzer(args.credentials_path)

    # List all collections
    print("Collections in the database:")
    collections = analyzer.list_collections()
    print(collections)

    if args.collection:
        print(f"\nPerforming EDA on collection: {args.collection}")
        
        # Get the document count for the specified collection
        print(f"\n1. Document count in collection '{args.collection}':")
        doc_count = analyzer.get_collection_document_count()
        print(doc_count)

        # Get a sample document from the specified collection
        print(f"\n2. Sample document from '{args.collection}':")
        sample_doc = analyzer.get_sample_document(args.collection)
        print(sample_doc)

        # Get the shape of the specified collection (number of documents and fields)
        print(f"\n3. Shape of collection '{args.collection}':")
        shape = analyzer.get_collection_shape(args.collection)
        print(shape)

        # Get non-numeric stats
        print(f"\n4. Non-numeric stats for collection '{args.collection}':")
        non_numeric_stats = analyzer.get_non_numeric_stats(args.collection)
        print(non_numeric_stats)

        # Analyze data quality
        print(f"\n5. Data quality analysis for collection '{args.collection}':")
        data_quality = analyzer.analyze_data_quality(args.collection)
        print(data_quality)

        # Combine title and body into a new field
        analyzer.combine_title_and_body(args.collection)
        print(f"\n6. Combined title and body for collection '{args.collection}'.")

        # Calculate and plot label distribution
        print(f"\n7. Label distribution for collection '{args.collection}':")
        label_distribution = analyzer.calculate_label_distribution(args.collection)
        print(label_distribution)

        # Analyze word count by label
        print(f"\n8. Analyzing word count by label in collection '{args.collection}':")
        analyzer.analyze_word_count_by_label(args.collection)
        

        # Generate word cloud and plot n-grams for different labels
        # For Bug label
        label_value_bug = 0  # Example label value for Bug
        label_name_bug = "Bug"  # Label name for Bug
        print(f"\n9. Generating word cloud for label '{label_name_bug}' (label value {label_value_bug}):")
        analyzer.generate_wordcloud(args.collection, label_value_bug, label_name_bug)

        print(f"\n10. Plotting top N-grams for label '{label_name_bug}':")
        analyzer.plot_ngrams(args.collection, label_value_bug, label_name_bug, n=2, top_k=10)

        # For Question label
        label_value_question = 1  # Example label value for Question
        label_name_question = "Question"  # Label name for Question
        print(f"\n11. Generating word cloud for label '{label_name_question}' (label value {label_value_question}):")
        analyzer.generate_wordcloud(args.collection, label_value_question, label_name_question)

        print(f"\n12. Plotting top N-grams for label '{label_name_question}':")
        analyzer.plot_ngrams(args.collection, label_value_question, label_name_question, n=2, top_k=10)

        # For Feature label
        label_value_feature = 2  # Example label value for Feature
        label_name_feature = "Feature"  # Label name for Feature
        print(f"\n13. Generating word cloud for label '{label_name_feature}' (label value {label_value_feature}):")
        analyzer.generate_wordcloud(args.collection, label_value_feature, label_name_feature)

        print(f"\n14. Plotting top N-grams for label '{label_name_feature}':")
        analyzer.plot_ngrams(args.collection, label_value_feature, label_name_feature, n=2, top_k=10)
