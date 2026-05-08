# ML section

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn import svm
from sklearn.metrics import accuracy_score, classification_report
import joblib


df = pd.read_csv('D:\\ai_shopping_assistant\data\processed\clean_products.csv')

X = df['clean_text']
y = df['label']



vectorizer = TfidfVectorizer(max_features=5000)

X_vectorized = vectorizer.fit_transform(X)



X_train, X_test, y_train, y_test = train_test_split(
    X_vectorized,
    y,
    test_size=0.2,
    random_state=42
)



model = svm.SVC()

model.fit(X_train, y_train)



y_pred = model.predict(X_test)



accuracy = accuracy_score(y_test, y_pred)

print(f'Accuracy: {accuracy}')

print(classification_report(y_test, y_pred))



joblib.dump(model, 'models/ml_model.pkl')
joblib.dump(vectorizer, '/models/tfidf_vectorizer.pkl')

print('ML model saved successfully.')