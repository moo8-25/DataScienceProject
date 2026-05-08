# RAG + LLM section

import pandas as pd
import faiss
import numpy as np

from sentence_transformers import SentenceTransformer
from transformers import pipeline


df = pd.read_csv('D:\\ai_shopping_assistant\data\processed\clean_products.csv')



embedding_model = SentenceTransformer(
    'all-MiniLM-L6-v2'
)


embeddings = embedding_model.encode(
    df['clean_text'].tolist(),
    show_progress_bar=True
)

embeddings = np.array(embeddings).astype('float32')



index = faiss.IndexFlatL2(
    embeddings.shape[1]
)

index.add(embeddings)



generator = pipeline(
    "text-generation",
    model="TinyLlama/TinyLlama-1.1B-Chat-v1.0"
)

def search_products(query, top_k=3):


    query_embedding = embedding_model.encode([query])

    query_embedding = np.array(
        query_embedding
    ).astype('float32')


    distances, indices = index.search(
        query_embedding,
        top_k
    )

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



def generate_rag_response(query):


    results = search_products(query)


    context = ""

    for item in results:

        context += f"""

Product Name: {item['Product Name']}
Category: {item['Category']}
Price: {item['Price']}
Description: {item['Description']}

"""


    prompt = f"""

You are an AI shopping assistant.

User Question:
{query}

Relevant Products:
{context}

Task:
Recommend the best products for the user.
Explain why they are good choices.

"""


    response = generator(
    prompt,
    max_new_tokens=200,
    temperature=0.7,
    do_sample=True
)
    return response[0]['generated_text']



if __name__ == '__main__':

    query = "best outdoor skateboard"

    response = generate_rag_response(query)

    print("\nAI Shopping Assistant Response:\n")

    print(response)