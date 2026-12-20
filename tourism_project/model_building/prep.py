import pandas as pd
from sklearn.model_selection import train_test_split

df = pd.read_csv("tourism_project/data/tourism.csv")

# Remove unnecessary columns: the customer identifier and any saved pandas index
drop_cols = ["CustomerID"] + [c for c in df.columns if c.startswith("Unnamed")]
df.drop(columns=drop_cols, inplace=True)

# Clean categorical values
obj_cols = df.select_dtypes(include="object").columns
df[obj_cols] = df[obj_cols].apply(lambda s: s.str.strip())
df["Gender"] = df["Gender"].replace({"Fe Male": "Female"})

# Remove duplicate records
df.drop_duplicates(inplace=True)

# NOTE: categorical columns are intentionally left as raw strings.
# The training pipeline one-hot-encodes them, and the Streamlit app also sends
# raw string values, so training and serving use the same representation.

X = df.drop(columns=["ProdTaken"])
y = df["ProdTaken"]

# stratify=y keeps the (imbalanced) purchase ratio consistent across splits
Xtrain, Xtest, ytrain, ytest = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

Xtrain.to_csv("Xtrain.csv", index=False)
Xtest.to_csv("Xtest.csv", index=False)
ytrain.to_csv("ytrain.csv", index=False)
ytest.to_csv("ytest.csv", index=False)

print("Dropped columns:", drop_cols)
print("Cleaned data shape:", df.shape)
print("Data prepared: train/test splits written.")
print(f"Xtrain: {Xtrain.shape}, Xtest: {Xtest.shape}")
