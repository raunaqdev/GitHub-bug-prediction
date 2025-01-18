import pandas as pd
import joblib
import argparse
import sys
import os
from sklearn.feature_extraction.text import CountVectorizer

# Add the parent directory of 'scripts' to sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
from scripts.preprocessing import DataProcessor

def load_and_predict(input_file, model_file='models/logistic_regression_model.pkl', vectorizer_file='models/count_vectorizer.pkl'):
    """
    Loads the processed test data, applies the trained model, and generates predictions.
    """
    # Load the processed data
    data = pd.read_csv(input_file)

    # Assuming you're using the 'lemmatized_text' column for prediction
    X_test = data['lemmatized_text']

    # Check for NaN values in the 'lemmatized_text' column and drop them if any
    if X_test.isnull().any():
        print("Warning: Missing values found in 'lemmatized_text'. Dropping rows with missing values.")
        data = data.dropna(subset=['lemmatized_text'])
        X_test = data['lemmatized_text']

    # Load the trained model
    try:
        model = joblib.load(model_file)  # Load your trained Logistic Regression model
    except FileNotFoundError:
        print(f"Model file {model_file} not found.")
        raise

    # Try loading the CountVectorizer
    try:
        vectorizer = joblib.load(vectorizer_file)  # Load the fitted CountVectorizer
    except FileNotFoundError:
        print(f"Vectorizer file {vectorizer_file} not found. Refitting the vectorizer...")
        vectorizer = CountVectorizer()
        vectorizer.fit(X_test)  # Fit it on the test data (should match training data)

    # Convert text to features (using CountVectorizer)
    X_test_counts = vectorizer.transform(X_test)

    # Perform predictions
    predictions = model.predict(X_test_counts)

    # Save predictions to a file
    output_df = pd.DataFrame({'text': X_test, 'predictions': predictions})
    output_df.to_csv('data/predictions_embold_test.csv', index=False)

    print("Predictions saved to data/predictions_embold_test.csv")

def main():
    processed_data_path = "data/processed/processed_embold_test.csv"
    model_file = 'models/logistic_regression_model.pkl'
    vectorizer_file = 'models/count_vectorizer.pkl'

    # Check if the processed data already exists
    if not os.path.exists(processed_data_path):
        print(f"Processed data not found at {processed_data_path}. Running DataProcessor...")
        
        # Run DataProcessor to preprocess the 'embold_test' data
        processor = DataProcessor('credentials/guest_credentials_mongodb.json', 'Group_2', 'embold_test')

        # Perform text cleaning, tokenization, and lemmatization
        processor.text_cleaning('body', 'cleaned_body')
        processor.tokenize_text('cleaned_body', 'tokenized_text')
        processor.lemmatize_text('cleaned_body', 'lemmatized_text')

        # Save the processed data
        processor.save_data(processed_data_path)
        print("Data preprocessing complete and saved.")
    else:
        print(f"Processed data already exists at {processed_data_path}. Skipping preprocessing.")
    
    # Now that we have processed data, proceed with prediction
    load_and_predict(processed_data_path, model_file, vectorizer_file)

if __name__ == "__main__":
    main()
