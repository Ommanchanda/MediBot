from langchain_community.document_loaders import PyPDFLoader, DirectoryLoader
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
import traceback
from pathlib import Path


def load_pdf_files(data):
    loader = DirectoryLoader(data, glob='*.pdf', loader_cls=PyPDFLoader)
    documents = loader.load()
    return documents


def create_chunks(extracted_data, chunk_size=500, chunk_overlap=50):
    import uuid
    class SimpleDoc:
        def __init__(self, page_content, metadata=None, id=None):
            self.page_content = page_content
            self.metadata = metadata or {}
            self.id = id or str(uuid.uuid4())

    chunks = []
    for doc in extracted_data:
        # support both object with attribute and dict-like
        text = getattr(doc, 'page_content', None)
        if text is None:
            try:
                text = doc['page_content']
            except Exception:
                text = str(doc)

        metadata = getattr(doc, 'metadata', None)
        if metadata is None:
            try:
                metadata = doc.get('metadata', {})
            except Exception:
                metadata = {}

        if not text:
            continue

        start = 0
        text_len = len(text)
        while start < text_len:
            end = start + chunk_size
            chunk_text = text[start:end]
            chunk_meta = dict(metadata)
            chunk_meta.update({'chunk_start': start, 'chunk_end': min(end, text_len)})
            chunks.append(SimpleDoc(chunk_text, metadata=chunk_meta))
            start = end - chunk_overlap if end - chunk_overlap > start else end

    return chunks


def get_embedding_model():
    embedding_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    return embedding_model


def main():
    try:
        DATA_PATH = "data/"
        print(f"Loading PDF files from: {DATA_PATH}")
        documents = load_pdf_files(data=DATA_PATH)
        print(f"Loaded {len(documents)} documents")

        print("Creating text chunks...")
        text_chunks = create_chunks(extracted_data=documents)
        print(f"Created {len(text_chunks)} text chunks")

        print("Loading embedding model...")
        embedding_model = get_embedding_model()
        print("Embedding model ready")

        DB_FAISS_PATH = Path("vectorstore/db_faiss")
        DB_FAISS_PATH.parent.mkdir(parents=True, exist_ok=True)

        print(f"Creating FAISS vectorstore and saving to: {DB_FAISS_PATH}")
        db = FAISS.from_documents(text_chunks, embedding_model)
        db.save_local(str(DB_FAISS_PATH))
        print("Vectorstore saved successfully")

    except Exception as e:
        print("An error occurred:")
        traceback.print_exc()


if __name__ == "__main__":
    main()