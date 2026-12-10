import os
import streamlit as st

from dotenv import load_dotenv
from groq import Groq

from rag_engine import (
    extract_text,
    build_vector_store,
    retrieve_chunks
)


# Load environment variables
load_dotenv()

st.set_page_config(
    page_title="AI Document Chatbot",
    page_icon="📚",
    layout="wide"
)

st.title("📚 AI Document Chatbot")
st.write(
    "Upload your documents and ask questions about their content."
)


# Groq configuration
api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    st.error("Groq API key not found. Check your .env file.")
    st.stop()

client = Groq(api_key=api_key)

model_name = "openai/gpt-oss-20b"


# Session state
if "vector_store" not in st.session_state:
    st.session_state.vector_store = None

if "messages" not in st.session_state:
    st.session_state.messages = []

if "document_names" not in st.session_state:
    st.session_state.document_names = []


# Sidebar
with st.sidebar:

    st.header("Upload Documents")

    uploaded_files = st.file_uploader(
        "Choose your documents",
        type=[
            "pdf",
            "docx",
            "pptx",
            "xlsx",
            "csv",
            "txt",
            "md"
        ],
        accept_multiple_files=True
    )

    if st.button("Process Documents", use_container_width=True):

        if not uploaded_files:
            st.warning("Please upload at least one document.")

        else:

            documents = []
            errors = []

            with st.spinner("Reading your documents..."):

                for uploaded_file in uploaded_files:

                    try:
                        text = extract_text(uploaded_file)

                        documents.append((
                            uploaded_file.name,
                            text
                        ))

                    except Exception as error:
                        errors.append(
                            f"{uploaded_file.name}: {error}"
                        )

                if documents:

                    try:
                        st.session_state.vector_store = (
                            build_vector_store(documents)
                        )

                        st.session_state.document_names = [
                            name for name, text in documents
                        ]

                        st.session_state.messages = []

                        st.success(
                            f"{len(documents)} document(s) processed!"
                        )

                    except Exception as error:
                        st.error(f"Processing failed: {error}")

                for error in errors:
                    st.warning(error)

    if st.session_state.document_names:

        st.subheader("Uploaded Documents")

        for name in st.session_state.document_names:
            st.write("📄", name)

    if st.button("Clear Chat"):
        st.session_state.messages = []
        st.rerun()


# Display previous chat messages
for message in st.session_state.messages:

    with st.chat_message(message["role"]):
        st.markdown(message["content"])


# Chat input
question = st.chat_input(
    "Ask a question about your documents..."
)

if question:

    if st.session_state.vector_store is None:

        st.warning("Please upload and process documents first.")

    else:

        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):

            with st.spinner("Finding the answer..."):

                try:

                    # Retrieve relevant document chunks
                    matches = retrieve_chunks(
                        question,
                        st.session_state.vector_store,
                        top_k=4
                    )

                    context = "\n\n".join(
                        [
                            f"Source: {item['source']}\n"
                            f"Content: {item['text']}"
                            for item in matches
                        ]
                    )

                    prompt = f"""
You are an AI document assistant.

Answer the user's question using only the
information provided in the document context.

If the answer is not available in the context,
clearly say:
"The uploaded documents do not contain this information."

Do not invent facts.

DOCUMENT CONTEXT:
{context}

USER QUESTION:
{question}
"""

                    response = client.chat.completions.create(
                        model=model_name,
                        messages=[
                            {
                                "role": "user",
                                "content": prompt
                            }
                        ],
                        temperature=0.2
                    )

                    answer = response.choices[0].message.content

                    st.markdown(answer)

                    # Display sources
                    st.subheader("📌 Sources")

                    for item in matches:
                        st.caption(
                            f"Document: {item['source']} "
                            f"| Similarity: {item['score']:.3f}"
                        )

                    # Save chat
                    st.session_state.messages.append({
                        "role": "user",
                        "content": question
                    })

                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": answer
                    })

                except Exception as error:

                    st.error(f"Error: {error}")