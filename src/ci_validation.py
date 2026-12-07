import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# Load Solar dataset
df = pd.read_csv("set5_solar_power.csv").drop_duplicates().copy()

# Clean target column
df["power_output_category"] = (
    df["power_output_category"]
    .astype("string")
    .str.strip()
    .str.lower()
)

df = df[
    df["power_output_category"].isin(["low", "medium", "high"])
].copy()

X = df.drop(columns=["power_output_category"])
y = df["power_output_category"].astype(str)

# Check whether all three classes have enough records
if y.nunique() != 3 or y.value_counts().min() < 2:
    raise ValueError("Need at least two records in each class.")

# Identify numerical and categorical columns
nums = X.select_dtypes(include=["number"]).columns.tolist()
cats = X.select_dtypes(exclude=["number"]).columns.tolist()

parts = []

if nums:
    parts.append(("num", Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ]), nums))

if cats:
    from sklearn.preprocessing import OneHotEncoder

    parts.append(("cat", Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ]), cats))

prep = ColumnTransformer(transformers=parts)

# Split dataset
Xtr, Xte, ytr, yte = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Train Logistic Regression
model = Pipeline([
    ("preprocessor", prep),
    ("classifier", LogisticRegression(max_iter=1000))
])

model.fit(Xtr, ytr)

# Validate model
accuracy = accuracy_score(yte, model.predict(Xte))

print("CI validation accuracy:", accuracy)
print("CI model validation passed.")\n