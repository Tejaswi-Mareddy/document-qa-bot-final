import os
import pickle

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import FakeEmbeddings

DATA_FOLDER = "data"
DB_PATH = "db/faiss_index"


def load_documents():
    documents = []

    for file in os.listdir(DATA_FOLDER):

        if file.endswith(".txt"):

            path = os.path.join(DATA_FOLDER, file)

            with open(path, "r", encoding="utf-8") as f:
                text = f.read()

            documents.append(
                {
                    "text": text,
                    "source": file
                }
            )

            print(f"Loaded {file}")

    return documents


def create_chunks(documents):

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )

    chunks = []
    metadata = []

    for doc in documents:

        split_texts = splitter.split_text(doc["text"])

        for chunk in split_texts:

            chunks.append(chunk)

            metadata.append(
                {
                    "source": doc["source"]
                }
            )

    return chunks, metadata


def create_vector_store(chunks, metadata):

    embeddings = FakeEmbeddings(size=768)

    vector_store = FAISS.from_texts(
        texts=chunks,
        embedding=embeddings,
        metadatas=metadata
    )

    vector_store.save_local(DB_PATH)

    print("\nVector database saved.")


if __name__ == "__main__":

    docs = load_documents()

    chunks, metadata = create_chunks(docs)

    print(f"\nChunks created: {len(chunks)}")

    create_vector_store(chunks, metadata)