# RAG section

import pandas as pd
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

df = pd.read_csv('D:\\ai_shopping_assistant\data\processed\clean_products.csv')


embedding_model = SentenceTransformer('all-MiniLM-L6-v2')

embeddings = embedding_model.encode(
    df['clean_text'].tolist(),
    show_progress_bar=True
)

embeddings = np.array(embeddings).astype('float32')


index = faiss.IndexFlatL2(embeddings.shape[1])
index.add(embeddings)


def search_products(query, top_k=5):

    query_embedding = embedding_model.encode([query])
    query_embedding = np.array(query_embedding).astype('float32')

    distances, indices = index.search(query_embedding, top_k)

    results = []

    for idx in indices[0]:

        product = {
            'Product Name': df.iloc[idx]['Product Name'],
            'Category': df.iloc[idx]['Main_Category'],
            'Price': df.iloc[idx]['Selling Price'],
            'Description': df.iloc[idx]['About Product']
        }

        results.append(product)

    return results


if __name__ == '__main__':

    query = 'best outdoor skateboard'

    results = search_products(query)

    for item in results:
        print(item)