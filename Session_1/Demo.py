from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

# 1. Load data: 569 tumours, 30 numeric features, label = malignant or benign
X, y = load_breast_cancer(return_X_y=True)

# 2. Hold out 25% as a test set the model never sees while training
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

# 3. Train trees of growing depth and compare train vs test accuracy
print(f"{'depth':>5} {'train acc':>10} {'test acc':>9}")
for depth in [1, 2, 3, 5, 8, None]:
    model = DecisionTreeClassifier(max_depth=depth, random_state=42)
    model.fit(X_train, y_train)
    train_acc = model.score(X_train, y_train)
    test_acc = model.score(X_test, y_test)
    print(f"{str(depth):>5} {train_acc:>10.3f} {test_acc:>9.3f}")