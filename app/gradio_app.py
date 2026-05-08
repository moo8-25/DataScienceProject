import gradio as gr
from rag_system import search_products

def shopping_assistant(query):

    results = search_products(query)

    response = ''

    for idx, item in enumerate(results, start=1):

        response += f'''

Product {idx}
-------------------------
Name: {item['Product Name']}
Category: {item['Category']}
Price: {item['Price']}
Description: {item['Description']}

'''

    return response


interface = gr.Interface(
    fn=shopping_assistant,
    inputs=gr.Textbox(
        lines=2,
        placeholder='Enter your shopping question here...'
    ),
    outputs = gr.Textbox(label="Output", lines=15, max_lines=20),
    title='AI Shopping Assistant',
    description='Ask questions about products using AI + RAG'
)


interface.launch()