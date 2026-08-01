from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

def load_data():
    """Loads the Iris dataset and returns features and target."""
    iris = load_iris()
    return iris.data, iris.target

def train_model(X_train, y_train):
    """Trains a Logistic Regression model on the training data."""
    model = LogisticRegression(max_iter=200)
    model.fit(X_train, y_train)
    return model

def evaluate_model(model, X_test, y_test):
    """Evaluates the model's accuracy on the test set."""
    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)
    return accuracy

def run_pipeline():
    """Runs the full pipeline of loading, training, and evaluation."""
    X, y = load_data()
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
    model = train_model(X_train, y_train)
    accuracy = evaluate_model(model, X_test, y_test)
    return model, accuracy

if __name__ == "__main__":
    _, accuracy = run_pipeline()
    print(f"Model trained successfully. Accuracy: {accuracy:.4f}")
