import google.generativeai as genai

from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import FakeEmbeddings

from src.config import *

genai.configure(api_key=GEMINI_API_KEY)

embeddings = FakeEmbeddings(size=768)

vector_store = FAISS.load_local(
    DB_PATH,
    embeddings,
    allow_dangerous_deserialization=True
)


def ask_question(question):

    docs = vector_store.similarity_search(
        question,
        k=TOP_K
    )

    context = ""

    citations = []

    for doc in docs:

        context += doc.page_content + "\n\n"

        citations.append(
            doc.metadata["source"]
        )

    prompt = f"""
Answer ONLY using the context below.

If answer is not found, say:

I cannot find the answer in the provided documents.

Context:
{context}

Question:
{question}
"""

    model = genai.GenerativeModel(
        "gemini-2.5-flash"
    )

    response = model.generate_content(prompt)

    return response.text, citations