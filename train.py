from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

def train_model():
    X, y = load_iris(return_X_y=True)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42)
    model = LogisticRegression(max_iter=200).fit(Xtr, ytr)
    acc = model.score(Xte, yte)
    print("Accuracy:", acc)
    return acc

if __name__ == "__main__":
    train_model()