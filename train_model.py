import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score
import joblib
import os
import sys
import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')


def train_and_save_model(data_path, model_path):
    
    # Step 1: Load the data
    try:
        data = pd.read_csv(data_path)
    except Exception as e:
        print(f"Error loading data: {e}")
        return None

    # Step 2: Define features and labels
    if 'text' not in data.columns or 'language' not in data.columns:
        print("CSV must contain 'text' and 'language' columns.")
        return None

    X = data['text']
    y = data['language']

    # Ensure no NaN values in text column
    X = X.fillna("")

    # Step 3: Split the data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    pipeline = Pipeline([
    ('tfidf', TfidfVectorizer(analyzer='char', ngram_range=(1,5))),
    ('clf', MultinomialNB(alpha=0.5))  # Laplace smoothing
    ])


    # Step 5: Train the model
    pipeline.fit(X_train, y_train)

    # Step 6: Evaluate the model
    y_pred = pipeline.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)

    # Step 7: Save the trained model
    try:
        joblib.dump(pipeline, model_path)
    except Exception as e:
        print(f"Error saving model: {e}")
        return None

    # Step 8: Return accuracy
    return accuracy
    

# --- Main execution block ---
if __name__ == "__main__":
    # Define file paths
    CLEAN_DATA_FILE = 'Language_Detection_Cleaned.csv'
    MODEL_OUTPUT_FILE = 'language_detection_model.joblib'

    model_accuracy = train_and_save_model(CLEAN_DATA_FILE, MODEL_OUTPUT_FILE)

    if model_accuracy is not None:
        print("\n--- Training Complete ---")
        print(f"Model saved to: {MODEL_OUTPUT_FILE}")
        print(f"Model Accuracy on Test Data: {model_accuracy:.4f}")
    else:
        print("\nModel training failed. Please check the error messages above.")


    print("\n--- Testing the saved model with sample inputs ---")
    if os.path.exists(MODEL_OUTPUT_FILE):
        loaded_model = joblib.load(MODEL_OUTPUT_FILE)

        sample_inputs = [
            "This is a test of the language detection system.", # English
            "Ceci est un test du système de détection de langue.", # French
            "Este es un sistema de prueba de detección de idioma.", # Spanish
            "Это тест системы определения языка.", # Russian
            "هذا اختبار لنظام كشف اللغة", # Arabic
            "Questo è un test del sistema di rilevamento della lingua.", # Italian
            "Dit is een test van het taaldetectiesysteem." # Dutch
        ]

        # Make predictions
        predictions = loaded_model.predict(sample_inputs)

        # Print the results
        for i, text in enumerate(sample_inputs):
            print(f"Input: '{text}'")
            print(f"--> Predicted Language: {predictions[i]}\n")
    else:
        print(f"Error: Model file '{MODEL_OUTPUT_FILE}' not found. Cannot run demonstration.")
