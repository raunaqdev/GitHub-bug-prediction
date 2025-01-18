import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from pathlib import Path
import typer
from loguru import logger
from tqdm import tqdm

app = typer.Typer()

def read_data(file_path: str) -> pd.DataFrame:
    """
    Reads a dataset from a CSV file.

    Args:
        file_path (str): Path to the CSV file to be read.

    Returns:
        pd.DataFrame: A DataFrame containing the loaded dataset.

    Raises:
        FileNotFoundError: If the specified file path does not exist.
        Exception: For other errors that might occur while reading the file.
    """
    try:
        df = pd.read_csv(file_path)
        logger.info(f"Data successfully loaded from {file_path}")
        return df
    except FileNotFoundError:
        logger.error(f"File not found at {file_path}. Please check the path.")
        raise
    except Exception as e:
        logger.error(f"An error occurred while reading the data: {e}")
        raise

def preprocess_data(df: pd.DataFrame) -> tuple:
    """
    Preprocesses the dataset by handling NaN values and vectorizing the text data.

    Args:
        df (pd.DataFrame): A DataFrame containing the dataset with text data and labels.

    Returns:
        tuple: A tuple containing:
            - X (scipy.sparse.csr.csr_matrix): Matrix of token counts derived from the text data.
            - y (pd.Series): Series containing the labels corresponding to the text data.
            - vectorizer (CountVectorizer): A fitted CountVectorizer object used for text vectorization.
    """
    df = df.dropna(subset=['lemmatized_text'])
    logger.info("NaN values dropped from 'lemmatized_text' column.")
    
    vectorizer = CountVectorizer()
    X = vectorizer.fit_transform(df['lemmatized_text'])
    y = df['label']
    logger.info("Text data vectorized and ready for model training.")
    return X, y, vectorizer

def split_data(X, y) -> tuple:
    """
    Splits the data into training and testing sets.

    Args:
        X (scipy.sparse.csr.csr_matrix): Matrix of token counts derived from text data.
        y (pd.Series): Series containing the labels corresponding to the text data.

    Returns:
        tuple: A tuple containing:
            - X_train (scipy.sparse.csr.csr_matrix): Training data.
            - X_test (scipy.sparse.csr.csr_matrix): Testing data.
            - y_train (pd.Series): Labels for the training data.
            - y_test (pd.Series): Labels for the testing data.
    """
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    logger.info("Data split into training and testing sets.")
    return X_train, X_test, y_train, y_test

def train_model(X_train, y_train) -> RandomForestClassifier:
    """
    Trains a Random Forest Classifier model using the provided training data.

    Args:
        X_train (scipy.sparse.csr.csr_matrix): Training feature data.
        y_train (pd.Series): Labels for the training data.

    Returns:
        RandomForestClassifier: A trained Random Forest Classifier model.
    """
    model = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42)
    model.fit(X_train, y_train)
    logger.info("Model training completed.")
    return model

def evaluate_model(model: RandomForestClassifier, X_test, y_test) -> tuple:
    """
    Evaluates the trained model using the testing data.

    Args:
        model (RandomForestClassifier): The trained Random Forest Classifier model.
        X_test (scipy.sparse.csr.csr_matrix): Testing feature data.
        y_test (pd.Series): Labels for the testing data.

    Returns:
        tuple: A tuple containing:
            - accuracy (float): The accuracy score of the model on the testing data.
            - report (str): The classification report detailing precision, recall, and f1-score.
    """
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred)
    logger.info(f"Model accuracy: {accuracy}")
    logger.info("Model evaluation completed.")
    return accuracy, report

@app.command()
def main(
    processed_data_path: str = typer.Argument("data/processed/processed.csv", help="Path to the processed CSV file"),
    models_dir: str = typer.Argument("models", help="Path to the directory where models will be saved or loaded")
):
    """
    Main function to execute the text classification pipeline.

    This function reads the dataset, preprocesses the data (including vectorization),
    splits the data into training and testing sets, trains a Logistic Regression model,
    evaluates the model, and outputs the accuracy and classification report.

    Args:
        processed_data_path (str): Path to the CSV file containing the processed data.
        models_dir (str): Path to the directory where models will be saved or loaded.
    """
    # Read data from CSV file
    df = read_data(processed_data_path)
    
    # Preprocess the data
    X, y, vectorizer = preprocess_data(df)
    
    # Split the data into training and testing sets
    X_train, X_test, y_train, y_test = split_data(X, y)
    
    # Log training progress
    logger.info("Training model with a progress indicator.")
    for i in tqdm(range(10), total=10):
        if i == 5:
            logger.info("Midway through training progress.")
    
    # Train the model
    model = train_model(X_train, y_train)
    
    # Save the model (optional)
    model_save_path = Path(models_dir) / "random_forest_model.pkl"
    logger.info(f"Saving model to {model_save_path}")
    with open(model_save_path, "wb") as f:
        import pickle
        pickle.dump(model, f)

    # Save the vectorizer
    vectorizer_save_path = Path(models_dir) / "random_forest_vectorizer.pkl"
    logger.info(f"Saving vectorizer to {vectorizer_save_path}")
    with open(vectorizer_save_path, "wb") as f:
        pickle.dump(vectorizer, f)
    
    # Evaluate the model
    accuracy, report = evaluate_model(model, X_test, y_test)
    
    # Output the results
    print(f"\nAccuracy: {accuracy}")
    print(f"\nClassification Report:\n{report}")

if __name__ == "__main__":
    app()
