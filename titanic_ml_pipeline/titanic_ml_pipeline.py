import pandas as pd
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
import joblib
import numpy as np

# Load data
train_df = pd.read_csv('train.csv')
test_df = pd.read_csv('test.csv')

# Fill missing values in important columns
train_df['Age'].fillna(train_df['Age'].mean(), inplace=True)
train_df['Fare'].fillna(train_df['Fare'].mean(), inplace=True)
train_df['Embarked'].fillna(train_df['Embarked'].mode()[0], inplace=True)

# Feature engineering: Extract Title from Name
train_df['Title'] = train_df['Name'].apply(lambda x: x.split(',')[1].split('.')[0].strip())
test_df['Title'] = test_df['Name'].apply(lambda x: x.split(',')[1].split('.')[0].strip())

# Simplify titles by grouping rare ones
title_mapping = {
    'Mr': 'Mr', 'Mrs': 'Mrs', 'Miss': 'Miss', 'Master': 'Master',
    'Don': 'Rare', 'Rev': 'Rare', 'Dr': 'Rare', 'Mme': 'Rare',
    'Ms': 'Miss', 'Major': 'Rare', 'Lady': 'Rare', 'Sir': 'Rare',
    'Mlle': 'Miss', 'Col': 'Rare', 'Capt': 'Rare', 'Countess': 'Rare',
    'Jonkheer': 'Rare', 'Dona': 'Rare'
}
train_df['Title'] = train_df['Title'].map(title_mapping).fillna('Rare')
test_df['Title'] = test_df['Title'].map(title_mapping).fillna('Rare')

# Create FamilySize feature
train_df['FamilySize'] = train_df['SibSp'] + train_df['Parch'] + 1
test_df['FamilySize'] = test_df['SibSp'] + test_df['Parch'] + 1

# Define features to use
num_features = ['Age', 'Fare', 'FamilySize']
cat_features = ['Sex', 'Pclass', 'Embarked', 'Title']

# Prepare target and features
X = train_df[num_features + cat_features]
y = train_df['Survived']

# Pipelines for numeric and categorical features
num_pipeline = Pipeline([
    ('imputer', SimpleImputer(strategy='mean')),
    ('scaler', StandardScaler())
])

cat_pipeline = Pipeline([
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('onehot', OneHotEncoder(handle_unknown='ignore'))
])

# Combine pipelines
preprocessor = ColumnTransformer([
    ('num', num_pipeline, num_features),
    ('cat', cat_pipeline, cat_features)
])

# Full pipeline with logistic regression
full_pipeline = Pipeline([
    ('preprocessor', preprocessor),
    ('classifier', LogisticRegression(max_iter=200))
])

# Train model
full_pipeline.fit(X, y)

# Save the trained pipeline
joblib.dump(full_pipeline, 'titanic_pipeline.pkl')

# Example usage for test dataset prediction
# Make sure to fill missing values in test set similarly
test_df['Age'].fillna(train_df['Age'].mean(), inplace=True)
test_df['Fare'].fillna(train_df['Fare'].mean(), inplace=True)
test_df['Embarked'].fillna(train_df['Embarked'].mode()[0], inplace=True)

X_test = test_df[num_features + cat_features]
predictions = full_pipeline.predict(X_test)

#  Combine Name, Sex, and Predictions
test_df['Survived'] = predictions
test_df['Status'] = test_df['Survived'].apply(lambda x: 'Survived' if x == 1 else 'Not Survived')

#  Print results clearly
for index, row in test_df.iterrows():
    print(f"Name: {row['Name']} | Sex: {row['Sex']} | Status: {row['Status']}")

#  Optional: Save to CSV
test_df[['Name', 'Sex', 'Status']].to_csv('detailed_predictions.csv', index=False)
print("\n✅ File 'detailed_predictions.csv' created with Name, Sex, and Status columns!")



