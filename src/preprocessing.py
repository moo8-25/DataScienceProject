# Preprocessing

import pandas as pd
import re
import nltk
from sklearn.preprocessing import LabelEncoder
import joblib

nltk.download('stopwords')
from nltk.corpus import stopwords

stop_words = set(stopwords.words('english'))


def clean_text(text):
    text = str(text).lower()

    text = re.sub(r'[^a-zA-Z0-9 ]', ' ', text)

    words = text.split()

    words = [word for word in words if word not in stop_words]

    return ' '.join(words)

df= pd.read_csv('D:\\ai_shopping_assistant\data\\raw\marketing_sample_for_amazon_com-ecommerce__20200101_20200131__10k_data.csv')

df = df[[
    'Product Name',
    'Category',
    'Selling Price',
    'About Product'
]]



df.dropna(inplace=True)



df['Main_Category'] = df['Category'].apply(
    lambda x: x.split('|')[0].strip()
)



df['text'] = (
    df['Product Name'] + ' ' + df['About Product']
)



df['clean_text'] = df['text'].apply(clean_text)



encoder = LabelEncoder()

df['label'] = encoder.fit_transform(df['Main_Category'])



joblib.dump(encoder, '/content/label_encoder.pkl')



df.to_csv('D:\\ai_shopping_assistant\data\processed/clean_products.csv', index=False)

print('Preprocessing completed successfully.')