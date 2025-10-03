import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
import seaborn as sns
import numpy as np

# Load dataset
df = pd.read_csv("Housing.csv")

# Encode categorical variables if needed
df = pd.get_dummies(df, drop_first=True)

# Features and target (example: predict 'furnishingstatus_semi-furnished')
X = df.drop("furnishingstatus_semi-furnished", axis=1)
y = df["furnishingstatus_semi-furnished"]

# Normalize features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

# Try different K values
results = []
for k in [3, 5, 7, 9]:
    knn = KNeighborsClassifier(n_neighbors=k)
    knn.fit(X_train, y_train)
    y_pred = knn.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)
    results.append((k, acc))
    print(f"K={k}, Accuracy={acc}")
    print("Confusion Matrix:\n", cm)

# Save best results
with open("results.txt", "w") as f:
    for k, acc in results:
        f.write(f"K={k}, Accuracy={acc}\n")

# Decision boundary (only with 2 features for visualization)
X_vis = X_scaled[:, :2]
X_train_vis, X_test_vis, y_train_vis, y_test_vis = train_test_split(X_vis, y, test_size=0.2, random_state=42)

knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train_vis, y_train_vis)

x_min, x_max = X_vis[:, 0].min() - 1, X_vis[:, 0].max() + 1
y_min, y_max = X_vis[:, 1].min() - 1, X_vis[:, 1].max() + 1
xx, yy = np.meshgrid(np.arange(x_min, x_max, 0.1),
                     np.arange(y_min, y_max, 0.1))

Z = knn.predict(np.c_[xx.ravel(), yy.ravel()])
Z = Z.reshape(xx.shape)

plt.contourf(xx, yy, Z, alpha=0.3)
plt.scatter(X_vis[:, 0], X_vis[:, 1], c=y, edgecolors="k")
plt.title("KNN Decision Boundary (2 features)")
plt.savefig("decision_boundary.png")
plt.close()
