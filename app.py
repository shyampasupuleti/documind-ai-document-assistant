
"""
DocuMind - AI Document Assistant
Streamlit application.

Features:
- Multiple PDF uploads
- Persistent SQLite document management
- Per-document FAISS indexes
- Multi-document RAG retrieval
- Ollama and Gemini providers
- Page-level source citations
- Persistent chat sessions
- Document selection and deletion
- Charcoal & Orange professional interface
- No hover animations or hover effects

Only app.py is being changed.
"""

import html
import streamlit as st

import database
import document_manager

from rag_pipeline import (
    load_embedding_model,
    search_similar_chunks
)

from ai_provider import (
    get_ai_provider,
    ask_document_question
)


# ==========================================================
# PAGE CONFIGURATION
# ==========================================================

st.set_page_config(
    page_title="DocuMind | AI Document Assistant",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==========================================================
# DATABASE INITIALIZATION
# ==========================================================

database.initialize_database()


# ==========================================================
# PDF EXTRACTION COMPATIBILITY
# APP.PY ONLY
# ==========================================================

if hasattr(document_manager, "extract_pdf"):

    original_extract_pdf = document_manager.extract_pdf

    def compatible_extract_pdf(*args, **kwargs):

        password = kwargs.pop("password", None)

        if password:
            raise ValueError(
                "Password-protected PDFs are not supported "
                "by the current PDF extraction configuration."
            )

        return original_extract_pdf(*args, **kwargs)

    document_manager.extract_pdf = compatible_extract_pdf


# ==========================================================
# SESSION STATE
# ==========================================================

DEFAULTS = {
    "embedding_model": None,
    "active_chat_id": None,
    "selected_document_ids": [],
    "last_error": None
}

for key, value in DEFAULTS.items():

    if key not in st.session_state:
        st.session_state[key] = value


# ==========================================================
# CUSTOM CSS
# CHARCOAL & ORANGE
# ==========================================================

st.markdown("""
<style>

/* ==================================================
   COLOR PALETTE
================================================== */

:root {
    --charcoal: #252A31;
    --charcoal-light: #343B45;
    --orange: #E58A3A;
    --background: #F4F4F4;
    --white: #FFFFFF;
    --text: #41464E;
    --secondary: #747B84;
    --border: #E1E3E6;
}

/* ==================================================
   GLOBAL
================================================== */

.stApp {
    background-color: var(--background);
    color: var(--text);
}

.block-container {
    max-width: 1350px;
    padding-top: 1.5rem;
    padding-bottom: 3rem;
}

/* Remove animations and transitions */

*,
*::before,
*::after {
    transition: none !important;
    animation: none !important;
}

/* ==================================================
   SIDEBAR
================================================== */

[data-testid="stSidebar"] {
    background-color: var(--charcoal);
}

[data-testid="stSidebar"] * {
    color: #F4F4F4;
}

[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
    color: #E5E7EB;
}

/* ==================================================
   HERO
================================================== */

.hero {
    background: linear-gradient(
        120deg,
        #252A31 0%,
        #343B45 100%
    );
    padding: 38px;
    border-radius: 16px;
    margin-bottom: 28px;
    border-bottom: 4px solid var(--orange);
}

.hero-label {
    color: #F4B477;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 2px;
    text-transform: uppercase;
}

.hero-title {
    color: #FFFFFF;
    font-size: 38px;
    font-weight: 800;
    margin-top: 12px;
    margin-bottom: 8px;
}

.hero-description {
    color: #E5E7EB;
    font-size: 15px;
    line-height: 1.7;
    max-width: 750px;
}

/* ==================================================
   SECTION HEADINGS
================================================== */

.section-heading {
    color: var(--charcoal);
    font-size: 21px;
    font-weight: 750;
    margin-top: 12px;
    margin-bottom: 5px;
}

.section-description {
    color: var(--secondary);
    font-size: 13px;
    margin-bottom: 18px;
}

/* ==================================================
   CARDS
================================================== */

div[data-testid="stVerticalBlockBorderWrapper"] {
    background-color: #FFFFFF;
    border: 1px solid var(--border);
    border-radius: 13px;
}

.metric-card {
    background: #FFFFFF;
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 20px;
    min-height: 110px;
}

.metric-label {
    color: var(--secondary);
    font-size: 12px;
    font-weight: 650;
    text-transform: uppercase;
    letter-spacing: 0.8px;
}

.metric-value {
    color: var(--charcoal);
    font-size: 29px;
    font-weight: 800;
    margin-top: 8px;
}

/* ==================================================
   BUTTONS
================================================== */

.stButton button {
    background-color: #FFFFFF !important;
    color: #252A31 !important;
    border: 1px solid #D5D9DE !important;
    border-radius: 9px !important;
    font-weight: 700 !important;
    min-height: 42px;
    opacity: 1 !important;
    box-shadow: none !important;
    text-shadow: none !important;
    transform: none !important;
}

/* Normal button states */

.stButton button:hover,
.stButton button:focus,
.stButton button:active {
    background-color: #FFFFFF !important;
    color: #252A31 !important;
    border-color: #D5D9DE !important;
    opacity: 1 !important;
    box-shadow: none !important;
    transform: none !important;
}

/* Primary button states */

.stButton button[kind="primary"],
.stButton button[kind="primary"]:hover,
.stButton button[kind="primary"]:focus,
.stButton button[kind="primary"]:active {
    background-color: #E58A3A !important;
    color: #FFFFFF !important;
    border: 1px solid #E58A3A !important;
    opacity: 1 !important;
    box-shadow: none !important;
    transform: none !important;
}

/* Button text and icons */

.stButton button p,
.stButton button span,
.stButton button div {
    color: inherit !important;
    opacity: 1 !important;
}

/* Disabled buttons */

.stButton button:disabled {
    background-color: #E5E7EB !important;
    color: #626B75 !important;
    border-color: #D5D9DE !important;
    opacity: 1 !important;
}

/* ==================================================
   INPUTS
================================================== */

.stTextInput input,
.stTextArea textarea {
    border-radius: 9px;
    border: 1px solid var(--border);
    background: #FFFFFF;
    color: #252A31 !important;
    -webkit-text-fill-color: #252A31 !important;
    box-shadow: none !important;
}

.stTextInput input:focus,
.stTextArea textarea:focus {
    border-color: var(--orange) !important;
    box-shadow: none !important;
}

/* ==================================================
   SELECT BOXES
================================================== */

div[data-baseweb="select"] > div {
    border-radius: 9px;
    border-color: var(--border);
    box-shadow: none !important;
}

/* ==================================================
   FILE UPLOADER
================================================== */

div[data-testid="stFileUploader"] {
    background: #FFFFFF;
    border: 1px dashed #D5A06F;
    border-radius: 12px;
    padding: 16px;
}

/* ==================================================
   CHAT - TEXT VISIBILITY FIX
================================================== */

/* Chat message cards */

[data-testid="stChatMessage"] {
    background-color: #FFFFFF !important;
    color: #252A31 !important;
    border: 1px solid #E1E3E6 !important;
    border-radius: 12px !important;
}

/* Chat message content */

[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"],
[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] p,
[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] li,
[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] strong,
[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] span,
[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] h1,
[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] h2,
[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] h3,
[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] h4 {
    color: #252A31 !important;
    opacity: 1 !important;
}

/* Answer card */

.answer-card {
    background-color: #FFFFFF !important;
    color: #252A31 !important;
    border: 1px solid #E1E3E6 !important;
    border-left: 5px solid #E58A3A !important;
    border-radius: 12px !important;
    padding: 22px !important;
    line-height: 1.8 !important;
}

/* Source references */

.source-card {
    background-color: #FFFFFF !important;
    color: #252A31 !important;
    border: 1px solid #E1E3E6 !important;
    border-left: 4px solid #E58A3A !important;
    border-radius: 9px !important;
    padding: 13px !important;
    margin-bottom: 9px !important;
}

.source-card strong {
    color: #252A31 !important;
}

/* Chat input */

[data-testid="stChatInput"] textarea {
    color: #252A31 !important;
    background-color: #FFFFFF !important;
    -webkit-text-fill-color: #252A31 !important;
}

[data-testid="stChatInput"] textarea::placeholder {
    color: #747B84 !important;
    opacity: 1 !important;
}

/* ==================================================
   EXPANDERS
================================================== */

div[data-testid="stExpander"] {
    background: #FFFFFF;
    border: 1px solid var(--border);
    border-radius: 10px;
}

/* ==================================================
   DIVIDERS
================================================== */

hr {
    border-color: var(--border);
    margin-top: 25px;
    margin-bottom: 25px;
}

/* ==================================================
   FOOTER
================================================== */

.footer {
    text-align: center;
    color: var(--secondary);
    font-size: 12px;
    padding: 20px;
}

/* ==================================================
   REMOVE HOVER VISUAL EFFECTS
================================================== */

.metric-card:hover,
.source-card:hover,
.hero:hover {
    transform: none !important;
    box-shadow: none !important;
    filter: none !important;
}

</style>
""", unsafe_allow_html=True)


# ==========================================================
# HTML RENDERING HELPER
# ==========================================================

def render_html(content):

    if hasattr(st, "html"):
        st.html(content)
    else:
        st.markdown(
            content,
            unsafe_allow_html=True
        )


# ==========================================================
# HELPER FUNCTIONS
# ==========================================================

def get_documents():

    return database.get_all_documents()


def get_processed_documents():

    return [
        doc for doc in get_documents()
        if doc.get("status") == "processed"
    ]


def initialize_embedding_model():

    if st.session_state.embedding_model is None:

        with st.spinner("Loading embedding model..."):

            st.session_state.embedding_model = (
                load_embedding_model()
            )

    return st.session_state.embedding_model


def get_document_chunks(document_id):

    document = database.get_document(document_id)

    if not document:
        return []

    stored_chunks = database.get_document_chunks(
        document_id
    )

    chunks = []

    for item in stored_chunks:

        chunks.append({
            "text": item["chunk_text"],
            "source": document["filename"],
            "page": item["page_number"],
            "document_id": document_id,
            "chunk_id": item["id"],
            "embedding_id": item["embedding_id"]
        })

    return chunks


def retrieve_across_documents(
    question,
    document_ids,
    top_k=5
):

    embedding_model = initialize_embedding_model()

    all_results = []

    for document_id in document_ids:

        try:

            index = document_manager.load_document_index(
                document_id
            )

            chunks = get_document_chunks(document_id)

            if index is None or not chunks:
                continue

            results = search_similar_chunks(
                question,
                embedding_model,
                index,
                chunks,
                top_k=top_k
            )

            if results:
                all_results.extend(results)

        except Exception as error:

            st.warning(
                f"Could not search one document: {error}"
            )

    all_results.sort(
        key=lambda item: item.get("score", 0),
        reverse=True
    )

    return all_results[:top_k]


def get_active_chat():

    sessions = database.get_chat_sessions()

    active_id = st.session_state.active_chat_id

    if active_id and any(
        session["id"] == active_id
        for session in sessions
    ):
        return active_id

    if sessions:

        st.session_state.active_chat_id = sessions[0]["id"]

        return sessions[0]["id"]

    new_id = database.create_chat_session()

    st.session_state.active_chat_id = new_id

    return new_id


def create_new_chat():

    chat_id = database.create_chat_session(
        title="New conversation"
    )

    st.session_state.active_chat_id = chat_id


def render_sources(sources):

    if not sources:
        return

    st.markdown("#### 📚 Source References")

    for source in sources:

        if isinstance(source, dict):

            filename = html.escape(
                str(
                    source.get(
                        "source",
                        source.get(
                            "filename",
                            "Unknown document"
                        )
                    )
                )
            )

            page = source.get(
                "page",
                source.get("page_number")
            )

            label = (
                f"Page {page}"
                if page is not None
                else "Page unavailable"
            )

            st.markdown(
                f"""
                <div class="source-card">
                    <strong>📄 {filename}</strong>
                    <span style="color:#E58A3A;">
                        &nbsp; — &nbsp;
                        {html.escape(str(label))}
                    </span>
                </div>
                """,
                unsafe_allow_html=True
            )

        else:

            st.write(source)


# ==========================================================
# SIDEBAR
# ==========================================================

with st.sidebar:

    st.markdown("# 📄 DocuMind")

    st.caption("AI Document Intelligence")

    st.divider()

    st.markdown("### ⚙️ AI Configuration")

    provider_name = st.selectbox(
        "AI Provider",
        options=["ollama", "gemini"],
        format_func=lambda value: value.capitalize()
    )

    if provider_name == "ollama":

        ai_model = st.text_input(
            "Ollama Model",
            value="llama3.1:8b"
        )

        gemini_api_key = None

    else:

        ai_model = st.text_input(
            "Gemini Model",
            value="gemini-2.5-flash"
        )

        gemini_api_key = st.text_input(
            "Gemini API Key",
            type="password",
            placeholder="Enter your API key"
        )

    st.divider()

    st.markdown("### 💬 Conversations")

    if st.button(
        "＋ New Conversation",
        use_container_width=True
    ):

        create_new_chat()
        st.rerun()

    sessions = database.get_chat_sessions()

    if sessions:

        session_labels = {
            session["id"]: (
                session.get("title") or "New conversation"
            )
            for session in sessions
        }

        session_ids = list(session_labels.keys())

        if st.session_state.active_chat_id not in session_ids:

            st.session_state.active_chat_id = session_ids[0]

        selected_chat = st.selectbox(
            "Chat history",
            options=session_ids,
            format_func=lambda value: session_labels[value],
            key="chat_selector"
        )

        if selected_chat != st.session_state.active_chat_id:

            st.session_state.active_chat_id = selected_chat
            st.rerun()

        if st.button(
            "🗑️ Delete Current Conversation",
            use_container_width=True
        ):

            database.delete_chat_session(
                st.session_state.active_chat_id
            )

            st.session_state.active_chat_id = None
            st.rerun()

    st.divider()

    st.caption("DocuMind | Powered by RAG")


# ==========================================================
# MAIN HEADER
# ==========================================================

hero_html = """
<div class="hero">

    <div class="hero-label">
        AI-powered document intelligence
    </div>

    <div class="hero-title">
        📄 DocuMind
    </div>

    <div class="hero-description">
        Your intelligent document workspace.
        Upload multiple PDFs, search across documents,
        and get accurate AI-generated answers with
        page-level source references.
    </div>

</div>
"""

render_html(hero_html)


# ==========================================================
# DOCUMENT WORKSPACE
# ==========================================================

st.markdown(
    '<div class="section-heading">📁 Document Workspace</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="section-description">'
    'Upload and manage your PDF knowledge base.'
    '</div>',
    unsafe_allow_html=True
)

with st.container(border=True):

    st.markdown("**Upload PDF documents**")

    uploaded_files = st.file_uploader(
        "Choose PDF files",
        type=["pdf"],
        accept_multiple_files=True,
        help="You can upload multiple PDF documents."
    )

    force_ocr = st.checkbox(
        "Force OCR for scanned PDFs",
        value=False
    )

    process_clicked = st.button(
        "⚙️ Process Documents",
        type="primary",
        use_container_width=True
    )


# ==========================================================
# PROCESS DOCUMENTS
# ==========================================================

if process_clicked:

    if not uploaded_files:

        st.warning("Please select at least one PDF.")

    else:

        try:

            with st.spinner(
                "Processing PDFs, extracting text and building indexes..."
            ):

                results = document_manager.process_multiple_documents(
                    uploaded_files,
                    force_ocr=force_ocr
                )

            success_count = 0
            failure_count = 0

            for result in results:

                filename = result.get(
                    "filename",
                    "Unknown document"
                )

                if result.get("success"):

                    success_count += 1

                    if result.get("duplicate"):

                        st.info(
                            f"ℹ️ {filename}: Already processed."
                        )

                    else:

                        st.success(
                            f"✅ {filename}: Processed successfully. "
                            f"Pages: {result.get('page_count', 0)} | "
                            f"Chunks: {result.get('chunk_count', 0)}"
                        )

                else:

                    failure_count += 1

                    st.error(
                        f"❌ {filename}: "
                        f"{result.get('error', 'Processing failed')}"
                    )

            if success_count:

                st.success(
                    f"Successfully processed or recognized "
                    f"{success_count} document(s)."
                )

            if failure_count:

                st.warning(
                    f"{failure_count} document(s) could not be processed."
                )

            st.rerun()

        except Exception as error:

            st.error(
                f"Document processing failed: {error}"
            )


# ==========================================================
# KNOWLEDGE BASE OVERVIEW
# ==========================================================

documents = get_documents()

processed_documents = get_processed_documents()

st.divider()

st.markdown(
    '<div class="section-heading">📊 Knowledge Base Overview</div>',
    unsafe_allow_html=True
)

col1, col2, col3 = st.columns(3)

with col1:

    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">Total Documents</div>
        <div class="metric-value">{len(documents)}</div>
    </div>
    """, unsafe_allow_html=True)

with col2:

    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">Processed Documents</div>
        <div class="metric-value">{len(processed_documents)}</div>
    </div>
    """, unsafe_allow_html=True)

with col3:

    total_pages = sum(
        doc.get("page_count") or 0
        for doc in processed_documents
    )

    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">Total PDF Pages</div>
        <div class="metric-value">{total_pages}</div>
    </div>
    """, unsafe_allow_html=True)


# ==========================================================
# DOCUMENT MANAGEMENT
# ==========================================================

st.write("")

with st.expander(
    "📚 Manage Uploaded Documents",
    expanded=True
):

    if documents:

        for document in documents:

            col1, col2, col3 = st.columns([5, 2, 1])

            with col1:

                st.markdown(
                    f"**📄 {document['filename']}**"
                )

                st.caption(
                    f"{document.get('page_count', 0)} pages | "
                    f"{(document.get('file_size') or 0) / (1024 * 1024):.2f} MB"
                )

            with col2:

                status = document.get(
                    "status",
                    "unknown"
                )

                if status == "processed":

                    st.success("Processed")

                elif status == "failed":

                    st.error("Failed")

                elif status == "processing":

                    st.info("Processing")

                else:

                    st.warning(status.capitalize())

            with col3:

                if st.button(
                    "🗑️",
                    key=f"delete_{document['id']}",
                    help="Delete document"
                ):

                    try:

                        document_manager.remove_document(
                            document["id"]
                        )

                        st.session_state.selected_document_ids = [
                            item
                            for item in st.session_state.selected_document_ids
                            if item != document["id"]
                        ]

                        st.success(
                            f"{document['filename']} deleted."
                        )

                        st.rerun()

                    except Exception as error:

                        st.error(
                            f"Deletion failed: {error}"
                        )

            if document.get("error_message"):

                st.caption(
                    f"Processing error: {document['error_message']}"
                )

            st.divider()

    else:

        st.info(
            "No documents uploaded yet. Upload your first PDF above."
        )


# ==========================================================
# DOCUMENT SELECTION
# ==========================================================

st.divider()

st.markdown(
    '<div class="section-heading">🎯 Search Scope</div>',
    unsafe_allow_html=True
)

st.caption(
    "Choose which processed documents DocuMind should search."
)

valid_ids = [
    doc["id"]
    for doc in processed_documents
]

# Keep only currently valid selections.

st.session_state.selected_document_ids = [
    doc_id
    for doc_id in st.session_state.selected_document_ids
    if doc_id in valid_ids
]

if valid_ids:

    if st.button(
        "Select All Documents",
        use_container_width=True
    ):

        st.session_state.selected_document_ids = valid_ids.copy()
        st.rerun()

    selected_ids = st.multiselect(
        "Select documents",
        options=valid_ids,
        format_func=lambda doc_id: next(
            (
                doc["filename"]
                for doc in processed_documents
                if doc["id"] == doc_id
            ),
            str(doc_id)
        ),
        key="selected_document_ids"
    )

else:

    st.info(
        "Process at least one PDF to enable document search."
    )


# ==========================================================
# CHAT INTERFACE
# ==========================================================

st.divider()

st.markdown(
    '<div class="section-heading">💬 Ask Your Documents</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="section-description">'
    'Ask questions in natural language and receive '
    'answers grounded in your selected PDF documents.'
    '</div>',
    unsafe_allow_html=True
)


active_chat_id = get_active_chat()

chat_messages = database.get_chat_messages(
    active_chat_id
)

for message in chat_messages:

    with st.chat_message(message["role"]):

        st.markdown(
            message["content"]
        )

        if message["role"] == "assistant":

            sources = message.get("sources", [])

            if sources:

                with st.expander("📚 View Sources"):

                    render_sources(sources)


# ==========================================================
# QUESTION INPUT
# ==========================================================

question = st.chat_input(
    "Ask something about your documents..."
)


if question:

    if not st.session_state.selected_document_ids:

        st.warning(
            "Please select at least one processed document."
        )

    elif provider_name == "gemini" and not gemini_api_key:

        st.warning(
            "Please enter your Gemini API key in the sidebar."
        )

    else:

        try:

            database.save_chat_message(
                session_id=active_chat_id,
                role="user",
                content=question
            )

            with st.chat_message("user"):

                st.markdown(question)

            with st.chat_message("assistant"):

                with st.spinner(
                    "Searching your documents..."
                ):

                    retrieved_chunks = retrieve_across_documents(
                        question,
                        st.session_state.selected_document_ids,
                        top_k=5
                    )

                if not retrieved_chunks:

                    answer = (
                        "I couldn't find relevant information "
                        "in the selected documents. "
                        "Try rephrasing your question."
                    )

                    sources = []
                    used_provider = provider_name

                else:

                    with st.spinner(
                        f"Generating answer using "
                        f"{provider_name.capitalize()}..."
                    ):

                        provider = get_ai_provider(
                            provider=provider_name,
                            model=ai_model,
                            api_key=gemini_api_key
                        )

                        response = ask_document_question(
                            question=question,
                            retrieved_chunks=retrieved_chunks,
                            provider=provider
                        )

                    answer = response["answer"]

                    sources = response.get(
                        "sources",
                        []
                    )

                    used_provider = response.get(
                        "provider",
                        provider_name
                    )

                st.markdown(answer)

                if sources:

                    with st.expander(
                        "📚 View Source References",
                        expanded=True
                    ):

                        render_sources(sources)

            database.save_chat_message(
                session_id=active_chat_id,
                role="assistant",
                content=answer,
                provider=str(used_provider),
                sources=sources
            )

            if len(chat_messages) == 0:

                database.update_chat_session_title(
                    active_chat_id,
                    question[:60]
                )

            st.rerun()

        except Exception as error:

            st.error(
                f"Unable to generate your answer: {error}"
            )


# ==========================================================
# FOOTER
# ==========================================================

st.divider()

footer_html = """
<div class="footer">

    <strong>DocuMind</strong>
    &nbsp; | &nbsp;
    AI Document Assistant

    <br><br>

    Powered by Streamlit, SQLite, FAISS,
    Sentence Transformers, Ollama and Gemini

</div>
"""

render_html(footer_html)
