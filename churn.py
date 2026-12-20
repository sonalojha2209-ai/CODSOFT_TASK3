import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

# 1. Load data
df = pd.read_csv("Churn_Modelling.csv")
print("Shape:", df.shape)
print(df.head())
print("\nChurn count (0 = stayed, 1 = left):")
print(df["Exited"].value_counts())

# 2. Cleaning: faltu columns hatao
df = df.drop(["RowNumber", "CustomerId", "Surname"], axis=1)

# 3. Text columns ko numbers me badlo
df = pd.get_dummies(df, columns=["Geography", "Gender"], drop_first=True)

X = df.drop("Exited", axis=1)
y = df["Exited"]
feature_names = X.columns

# 4. Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 5. Scaling
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# 6. Models
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
    "Gradient Boosting": GradientBoostingClassifier(random_state=42),
}

for name, model in models.items():
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    print("\n=====", name, "=====")
    print("Accuracy:", round(accuracy_score(y_test, pred), 4))
    print(confusion_matrix(y_test, pred))
    print(classification_report(y_test, pred, digits=3))

# 7. Feature importance (Random Forest) graph
rf = models["Random Forest"]
importance = pd.Series(rf.feature_importances_, index=feature_names).sort_values(ascending=False)
importance.head(10).sort_values().plot(kind="barh")
plt.title("Top 10 Factors Affecting Customer Churn")
plt.tight_layout()
plt.savefig("feature_importance.png")
print("\nGraph saved as feature_importance.png")
