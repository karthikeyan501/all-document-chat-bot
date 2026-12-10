import io
import os
import csv
import numpy as np

from pypdf import PdfReader
from docx import Document
from pptx import Presentation
from openpyxl import load_workbook
from sentence_transformers import SentenceTransformer
from transformers.utils import logging as transformers_logging


# Load embedding model
transformers_logging.disable_progress_bar()
embedding_model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)


# Extract text from uploaded documents
def extract_text(uploaded_file):

    filename = uploaded_file.name
    extension = os.path.splitext(filename)[1].lower()

    file_bytes = uploaded_file.getvalue()
    text = ""

    if extension == ".pdf":

        reader = PdfReader(io.BytesIO(file_bytes))

        for page in reader.pages:
            text += page.extract_text() or ""
            text += "\n"

    elif extension == ".docx":

        document = Document(io.BytesIO(file_bytes))

        for paragraph in document.paragraphs:
            text += paragraph.text + "\n"

        for table in document.tables:
            for row in table.rows:
                text += " | ".join(
                    cell.text for cell in row.cells
                ) + "\n"

    elif extension == ".pptx":

        presentation = Presentation(io.BytesIO(file_bytes))

        for slide in presentation.slides:
            for shape in slide.shapes:
                if shape.has_text_frame:
                    text += shape.text + "\n"

                if shape.has_table:
                    for row in shape.table.rows:
                        text += " | ".join(
                            cell.text for cell in row.cells
                        ) + "\n"

    elif extension == ".xlsx":

        workbook = load_workbook(
            io.BytesIO(file_bytes),
            data_only=True
        )

        for sheet in workbook.worksheets:
            text += f"\nSheet: {sheet.title}\n"

            for row in sheet.iter_rows(values_only=True):
                values = [
                    str(value) for value in row
                    if value is not None
                ]
                text += " | ".join(values) + "\n"

    elif extension == ".csv":

        decoded = file_bytes.decode("utf-8-sig")

        reader = csv.reader(io.StringIO(decoded))

        for row in reader:
            text += " | ".join(row) + "\n"

    elif extension in [".txt", ".md"]:

        text = file_bytes.decode("utf-8", errors="replace")

    else:
        raise ValueError(
            f"Unsupported document format: {extension}"
        )

    if not text.strip():
        raise ValueError(
            "No readable text found in this document."
        )

    return text


# Split text into chunks
def split_text(text, chunk_size=500, overlap=80):

    words = text.split()

    chunks = []

    start = 0

    while start < len(words):

        end = start + chunk_size

        chunk = " ".join(words[start:end])

        if chunk.strip():
            chunks.append(chunk)

        start += chunk_size - overlap

    return chunks


# Build vector store
def build_vector_store(documents):

    all_chunks = []

    for filename, text in documents:

        chunks = split_text(text)

        for chunk in chunks:
            all_chunks.append({
                "text": chunk,
                "source": filename
            })

    if not all_chunks:
        raise ValueError("No text chunks were created.")

    texts = [item["text"] for item in all_chunks]

    embeddings = embedding_model.encode(
        texts,
        convert_to_numpy=True
    )

    # Normalize embeddings for cosine similarity
    norms = np.linalg.norm(
        embeddings,
        axis=1,
        keepdims=True
    )

    embeddings = embeddings / np.maximum(norms, 1e-12)

    return {
        "chunks": all_chunks,
        "embeddings": embeddings
    }


# Retrieve relevant chunks
def retrieve_chunks(question, vector_store, top_k=4):

    query_embedding = embedding_model.encode(
        [question],
        convert_to_numpy=True
    )[0]

    query_norm = np.linalg.norm(query_embedding)

    query_embedding = query_embedding / max(
        query_norm, 1e-12
    )

    similarities = (
        vector_store["embeddings"] @ query_embedding
    )

    top_indices = np.argsort(similarities)[::-1][:top_k]

    results = []

    for index in top_indices:

        results.append({
            "text": vector_store["chunks"][index]["text"],
            "source": vector_store["chunks"][index]["source"],
            "score": float(similarities[index])
        })

    return results