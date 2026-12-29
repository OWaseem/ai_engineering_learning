import numpy as np
from sklearn.datasets import make_classification
from sklearn.dummy import DummyClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# ---------- Accuracy trap demo ----------
# 1,000 customers, only 5% of them churn (the class we care about)
X, y = make_classification(n_samples=1000, n_features=10, n_informative=4,
                           weights=[0.95], flip_y=0, class_sep=2.0,
                           random_state=42)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y)

# A "model" that always predicts "won't churn"
dummy = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)
print("Always-'no' model accuracy:", round(dummy.score(X_test, y_test), 3))
print(confusion_matrix(y_test, dummy.predict(X_test)))

# A real model: scaling + logistic regression in one pipeline
model = make_pipeline(StandardScaler(),
                      LogisticRegression(class_weight="balanced"))
model.fit(X_train, y_train)
pred = model.predict(X_test)
print("\nLogistic regression accuracy:", round(model.score(X_test, y_test), 3))
print(confusion_matrix(y_test, pred))
print(classification_report(y_test, pred, digits=3))

# ---------- Leakage demo ----------
# Pure random noise: no real pattern, so honest accuracy is about 50%
rng = np.random.RandomState(0)
X_noise = rng.normal(size=(100, 5000))
y_noise = rng.randint(0, 2, size=100)

# WRONG: pick the 20 "best" features using ALL the data, then cross-validate
X_selected = SelectKBest(f_classif, k=20).fit_transform(X_noise, y_noise)
leaky = cross_val_score(LogisticRegression(max_iter=1000), X_selected, y_noise, cv=5)
print("Leaky CV accuracy:  ", round(leaky.mean(), 3))

# RIGHT: feature selection inside the pipeline, so each fold picks on its own
honest_model = make_pipeline(SelectKBest(f_classif, k=20),
                             LogisticRegression(max_iter=1000))
honest = cross_val_score(honest_model, X_noise, y_noise, cv=5)
print("Honest CV accuracy: ", round(honest.mean(), 3))