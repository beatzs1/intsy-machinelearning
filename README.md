The dataset that was cleaned, modified, and will be used for Model Training is "init_cleaned_data.csv"


#libraries
import pandas as pd
from sklearn.model_selection import train_test_split

#code to read dataset
df = pd.read_csv('init_cleaned_data.csv') 

#code for splitting
X = df.drop(columns=["url","class_label"])
y = df["class_label"]

X_train, X_val, y_train, y_val = train_test_split(X, y, stratify=y, random_state=67, test_size=0.3)
X_validate, X_test, y_validate, y_test = train_test_split(X_val, y_val, stratify = y_val, random_state =67, test_size = 0.50)
