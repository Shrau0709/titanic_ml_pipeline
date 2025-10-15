from flask import Flask, render_template
import pandas as pd
import joblib

app = Flask(__name__)

@app.route('/')
def show_predictions():
    # Load saved model and test data
    model = joblib.load('titanic_pipeline.pkl')
    test_df = pd.read_csv('test.csv')
    train_df = pd.read_csv('train.csv')

    # Fill missing values like before
    test_df['Age'].fillna(train_df['Age'].mean(), inplace=True)
    test_df['Fare'].fillna(train_df['Fare'].mean(), inplace=True)
    test_df['Embarked'].fillna(train_df['Embarked'].mode()[0], inplace=True)

    # Feature engineering
    test_df['Title'] = test_df['Name'].apply(lambda x: x.split(',')[1].split('.')[0].strip())
    title_mapping = {
        'Mr': 'Mr', 'Mrs': 'Mrs', 'Miss': 'Miss', 'Master': 'Master',
        'Don': 'Rare', 'Rev': 'Rare', 'Dr': 'Rare', 'Mme': 'Rare',
        'Ms': 'Miss', 'Major': 'Rare', 'Lady': 'Rare', 'Sir': 'Rare',
        'Mlle': 'Miss', 'Col': 'Rare', 'Capt': 'Rare', 'Countess': 'Rare',
        'Jonkheer': 'Rare', 'Dona': 'Rare'
    }
    test_df['Title'] = test_df['Title'].map(title_mapping).fillna('Rare')
    test_df['FamilySize'] = test_df['SibSp'] + test_df['Parch'] + 1

    # Prepare features
    num_features = ['Age', 'Fare', 'FamilySize']
    cat_features = ['Sex', 'Pclass', 'Embarked', 'Title']
    X_test = test_df[num_features + cat_features]

    # Predictions
    predictions = model.predict(X_test)
    test_df['Survived'] = predictions
    test_df['Status'] = test_df['Survived'].apply(lambda x: 'Survived' if x == 1 else 'Not Survived')

    # Select columns for display
    results = test_df[['Name', 'Sex', 'Status']].to_dict(orient='records')
    return render_template('results.html', results=results)

if __name__ == '__main__':
    app.run(debug=True)
