
import streamlit as st
import re
import os
from collections import Counter
from acronym_resolver import resolve_domain_terms
from document_pipeline import chunk_pages, document_id, extract_pages
from local_rag import ChromaDocumentStore, LocalEmbedder
from qa_engine import retrieve_and_answer

st.set_page_config(
    page_title="Offline Defence Document Assistant",
    layout="wide",
)


ACRONYMS = {
    "DRDO": "Defence Research and Development Organisation",
    "ISRO": "Indian Space Research Organisation",
    "MoD": "Ministry of Defence",
    "IAF": "Indian Air Force",
    "HAL": "Hindustan Aeronautics Limited",
    "UAV": "Unmanned Aerial Vehicle",
    "AI": "Artificial Intelligence",
    "ML": "Machine Learning",
    "GPS": "Global Positioning System",
    "NATO": "North Atlantic Treaty Organization",
    "LCA": "Light Combat Aircraft"
}

STOP_WORDS = {
    "the", "and", "for", "that", "this", "with",
    "from", "was", "were", "are", "is", "has",
    "have", "had", "been", "being", "its", "their",
    "they", "them", "you", "your", "our", "but",
    "not", "also", "which", "who", "what", "when",
    "where", "how", "why", "will", "would", "could",
    "should", "can", "may", "might", "shall",
    "into", "over", "under", "after", "before",
    "about", "than", "then", "there", "here",
    "such", "more", "most", "some", "many",
    "other", "these", "those", "all", "any",
    "each", "both", "through", "during", "while",
    "its", "per", "as", "at", "by", "in", "on",
    "of", "to", "an", "a", "or", "be", "it"
}


def detect_acronyms(text):
    found = {}

    for short, full in ACRONYMS.items():
        pattern = r"(?<!\w)" + re.escape(short) + r"(?!\w)"

        if re.search(pattern, text, re.IGNORECASE):
            found[short] = full

    return found


def create_summary(pages):
    """Create an extractive baseline and retain the source page per sentence."""
    clean_sentences = []

    for page in pages:
        text = re.sub(r"\s+", " ", page["text"])
        text = re.sub(r"\b\d{1,3}\s+[ivx]+\b", " ", text, flags=re.IGNORECASE)
        for sentence in re.split(r"(?<=[.!?])\s+", text):
            sentence = sentence.strip()
            words = re.findall(r"\b[a-zA-Z]{3,}\b", sentence)
            if len(words) >= 8 and len(sentence) <= 600:
                clean_sentences.append((page["page"], sentence))

    if not clean_sentences:
        return "Not enough readable text for summary."

    all_words = []
    for _, sentence in clean_sentences:
        all_words.extend(
            word for word in re.findall(r"\b[a-zA-Z]{3,}\b", sentence.lower())
            if word not in STOP_WORDS
        )

    if not all_words:
        return "Not enough meaningful text for summary."

    frequency = Counter(all_words)
    max_frequency = max(frequency.values())
    for word in frequency:
        frequency[word] /= max_frequency

    scored_sentences = []
    for index, (page_number, sentence) in enumerate(clean_sentences):
        useful_words = [
            word for word in re.findall(r"\b[a-zA-Z]{3,}\b", sentence.lower())
            if word not in STOP_WORDS
        ]
        if useful_words:
            score = sum(frequency.get(word, 0) for word in useful_words) / len(useful_words)
            scored_sentences.append((score, index, page_number, sentence))

    selected = sorted(scored_sentences, key=lambda item: item[0], reverse=True)[:8]
    selected.sort(key=lambda item: item[1])
    return "\n\n".join(
        f"{sentence} [Page {page_number}]"
        for _, _, page_number, sentence in selected
    )


def find_answer(question, pages):

    keywords = set(
        re.findall(r'\b[a-zA-Z]{3,}\b', question.lower())
    )

    stop_words = {
        "what", "when", "where", "which", "who",
        "why", "how", "the", "and", "for", "are",
        "was", "is", "about", "does"
    }

    keywords -= stop_words

    results = []

    for page in pages:

        sentences = re.split(
            r'(?<=[.!?])\s+',
            page["text"]
        )

        for sentence in sentences:

            words = set(
                re.findall(
                    r'\b[a-zA-Z]{3,}\b',
                    sentence.lower()
                )
            )

            score = len(
                keywords.intersection(words)
            )

            if score > 0:
                results.append(
                    (score, page["page"], sentence.strip())
                )

    results.sort(
        key=lambda item: item[0],
        reverse=True
    )

    if not results:
        return "I cannot answer that from the uploaded document; no supporting passage was found."

    return "\n\n".join(
        f"Page {page}: {sentence}"
        for score, page, sentence in results[:5]
    )


# MAIN APPLICATION


st.markdown(
    """
    <style>
    .block-container {max-width: 1150px; padding-top: 2rem;}
    [data-testid="stSidebar"] {background: #f4f7fb;}
    .citation {color: #53657d; font-size: 0.9rem;}
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("Offline Defence Document Assistant")
st.caption("Ask questions over local defence PDFs. Documents, embeddings, and answers stay on this machine.")


@st.cache_resource

def get_store():
    return ChromaDocumentStore()


@st.cache_resource

def get_embedder():
    return LocalEmbedder()


store = get_store()

with st.sidebar:
    st.header("Add documents")
    uploaded_files = st.file_uploader(
        "Choose one or more PDF files",
        type=["pdf"],
        accept_multiple_files=True,
    )
    use_local_ocr = st.checkbox(
        "Run local OCR on pages with little selectable text",
        value=False,
        help="Requires Tesseract and local language data. OCR is optional.",
    )
    ocr_language = st.text_input("OCR language", value="eng")
    tessdata_path = st.text_input(
        "Tesseract tessdata folder (optional)",
        value=os.environ.get("TESSDATA_PREFIX", ""),
    )
    process_clicked = st.button(
        "Process PDFs",
        type="primary",
        disabled=not uploaded_files,
        use_container_width=True,
    )
    st.divider()
    st.caption("PDF extraction and indexing run locally. Nothing is sent to a paid API.")

if "preview_documents" not in st.session_state:
    st.session_state.preview_documents = {}
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if process_clicked and uploaded_files:
    try:
        embedder = get_embedder()
    except Exception as exc:
        st.error(f"Could not load the local embedding model: {exc}")
    else:
        with st.status("Processing uploaded PDFs...", expanded=True) as status:
            total_added = 0
            failed = False
            for uploaded in uploaded_files:
                pdf_bytes = uploaded.getvalue()
                doc_id = document_id(pdf_bytes)
                if store.has_document(doc_id):
                    st.write(f"Already indexed: {uploaded.name}")
                    continue
                try:
                    pages = extract_pages(
                        pdf_bytes,
                        ocr_enabled=use_local_ocr,
                        ocr_language=ocr_language.strip() or "eng",
                        tessdata=tessdata_path.strip() or None,
                    )
                    if not any(page["text"].strip() for page in pages):
                        st.error(
                            f"{uploaded.name}: no readable text was extracted. "
                            "If this is a scanned PDF, enable local OCR and check Tesseract."
                        )
                        failed = True
                        continue
                    chunks = chunk_pages(pages, uploaded.name, doc_id)
                    embeddings = embedder.encode([chunk["text"] for chunk in chunks])
                    indexed = store.add_document(chunks, embeddings)
                    total_added += indexed
                    st.session_state.preview_documents[doc_id] = {
                        "name": uploaded.name,
                        "pages": pages,
                    }
                    st.write(f"Indexed {uploaded.name}: {len(pages)} pages, {indexed} chunks")
                    if any(page["ocr_error"] for page in pages):
                        st.warning(f"{uploaded.name}: some pages could not be OCR-processed.")
                except Exception as exc:
                    st.error(f"Could not process {uploaded.name}: {exc}")
                    failed = True
            if total_added:
                st.success(f"Added {total_added} chunks to the local knowledge base.")
            elif not failed:
                st.info("The selected PDFs were already indexed.")
            status.update(
                label="Processing finished" if not failed else "Processing finished with errors",
                state="complete" if not failed else "error",
                expanded=False,
            )

indexed_documents = store.list_documents()
left, right = st.columns([3, 1])
with left:
    st.subheader("Your knowledge base")
with right:
    st.metric("Indexed PDFs", len(indexed_documents))
if indexed_documents:
    with st.expander("View indexed documents", expanded=False):
        for document in indexed_documents:
            st.write(f"- {document['document_name']}")
else:
    st.info("Upload a PDF and select **Process PDFs** to create your local knowledge base.")

st.divider()
st.subheader("Ask your documents")
if not indexed_documents:
    st.caption("Your chat will be ready after at least one PDF has been processed.")

for entry in st.session_state.chat_history:
    with st.chat_message(entry["role"]):
        st.markdown(entry["content"])
        if entry.get("citations"):
            st.caption("Sources: " + " | ".join(entry["citations"]))
        if entry.get("backend"):
            st.caption(f"Answer path: {entry['backend']}")
        if entry.get("hits"):
            with st.expander("Retrieved evidence"):
                for hit in entry["hits"]:
                    metadata = hit["metadata"]
                    st.markdown(
                        f"**{metadata['document_name']} - PDF page {metadata['page']}**"
                    )
                    st.write(hit["text"])

question = st.chat_input(
    "Ask a question about the indexed PDFs",
    disabled=not indexed_documents,
)
if question:
    st.session_state.chat_history.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        try:
            with st.spinner("Searching the local knowledge base and preparing an answer..."):
                result = retrieve_and_answer(question, store, get_embedder())
            st.markdown(result["answer"])
            citations = result.get("citations", [])
            if citations:
                st.caption("Sources: " + " | ".join(citations))
            if result.get("hits"):
                with st.expander("Retrieved evidence"):
                    for hit in result["hits"]:
                        metadata = hit["metadata"]
                        st.markdown(
                            f"**{metadata['document_name']} - PDF page {metadata['page']}**"
                        )
                        st.write(hit["text"])
            st.caption(f"Answer path: {result['backend']}")
            st.session_state.chat_history.append({
                "role": "assistant",
                "content": result["answer"],
                "citations": citations,
                "backend": result["backend"],
                "hits": result.get("hits", []),
            })
        except Exception as exc:
            message = f"I could not prepare an answer locally: {exc}"
            st.error(message)
            st.session_state.chat_history.append({"role": "assistant", "content": message})

with st.expander("Extracted text, summary, and terminology", expanded=False):
    preview_documents = st.session_state.preview_documents
    if not preview_documents:
        st.caption("Process a PDF in this session to inspect its extracted pages and summary.")
    else:
        preview_id = st.selectbox(
            "Document preview",
            list(preview_documents),
            format_func=lambda key: preview_documents[key]["name"],
        )
        selected = preview_documents[preview_id]
        pages = selected["pages"]
        full_text = "\n".join(page["text"] for page in pages)
        st.caption(
            f"{len(pages)} PDF pages | {len(full_text.split())} extracted words | "
            f"{sum(1 for page in pages if page['scanned'])} low-text pages"
        )
        st.markdown("**Extractive summary**")
        st.write(create_summary(pages))
        detected = detect_acronyms(full_text)
        if detected:
            st.markdown("**Common acronyms**")
            st.write(" | ".join(f"{short}: {long}" for short, long in detected.items()))
        terms = resolve_domain_terms(pages)
        if terms:
            st.markdown("**Contextual defence terms**")
            for result in terms:
                if result["candidate"]:
                    candidate = result["candidate"]
                    st.write(
                        f"**{result['term']}** - {candidate['expansion']} "
                        f"(evidence: PDF page {result['evidence']['page']})"
                    )
                else:
                    st.write(f"**{result['term']}** - unresolved from nearby context")
        st.markdown("**Extracted pages**")
        for page in pages:
            with st.expander(f"PDF page {page['page']}"):
                st.text(page["text"] or "No text extracted from this page.")

st.divider()
st.caption(
    "Offline Defence Document Assistant | Local PDF extraction, Sentence Transformers, "
    "ChromaDB, and local LLM inference"
)
