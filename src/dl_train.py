# DL section

import pandas as pd
from sklearn.model_selection import train_test_split
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, Dense, GlobalAveragePooling1D
from tensorflow.keras.utils import to_categorical
import joblib



df = pd.read_csv('D:\\ai_shopping_assistant\data\processed\clean_products.csv')

texts = df['clean_text']
labels = df['label']

num_classes = len(df['label'].unique())



max_words = 10000
max_len = 100


tokenizer = Tokenizer(num_words=max_words)
tokenizer.fit_on_texts(texts)

sequences = tokenizer.texts_to_sequences(texts)

X = pad_sequences(sequences, maxlen=max_len)

y = to_categorical(labels, num_classes=num_classes)



X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)



model = Sequential([
    Embedding(max_words, 128, input_length=max_len),
    GlobalAveragePooling1D(),
    Dense(128, activation='relu'),
    Dense(num_classes, activation='softmax')
])



model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)


model.fit(
    X_train,
    y_train,
    epochs=13,
    batch_size=32,
    validation_split=0.1
)



loss, accuracy = model.evaluate(X_test, y_test)

print(f'Deep Learning Accuracy: {accuracy}')



model.save('D:\\ai_shopping_assistant\models/dl_model.keras')
joblib.dump(tokenizer, 'D:\\ai_shopping_assistant\models/tokenizer.pkl')

print('Deep learning model saved successfully.')