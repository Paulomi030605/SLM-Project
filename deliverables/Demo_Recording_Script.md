# Demo recording script

## Before recording

1. Start the app from the repository root with `python -m streamlit run app.py` using the project's `.venv314` environment.
2. Upload `samples/Synthetic_Procurement_Demo.pdf`. It is fictional and safe to include in a public screen recording.
3. Select **Process PDFs** and wait for the status to complete.
4. Keep the recording limited to the app window. Do not show local paths, tokens, personal files, or the DAP/parliamentary PDFs.

## Three-minute walkthrough

### 0:00-0:20 - Introduction

"This is the Offline Defence Document Assistant. It indexes uploaded PDFs locally and answers from retrieved passages with document and page citations."

### 0:20-0:50 - Upload and processing

Show the upload area, select the synthetic demo PDF, click **Process PDFs**, and point out the page-aware processing status.

### 0:50-1:35 - Grounded question

Ask: "What does AoN mean in this fictional example?"

Show the answer and its filename/page citation. Open the evidence panel and compare the answer with the synthetic passage.

### 1:35-2:05 - Fact extraction

Ask: "How many suppliers returned the questionnaire?"

Show the short answer and the cited page. Verify that the cited passage contains the number.

### 2:05-2:30 - Missing evidence

Ask: "Which supplier won the tender?"

The fictional PDF does not name a winner. Show the not-found response and explain that the assistant should not guess.

### 2:30-2:50 - Local design

Explain that extraction, embeddings, ChromaDB, and the configured model run locally after model setup. State that the generator is an existing pretrained Qwen model, not a model fine-tuned for this project.

### 2:50-3:00 - Limitations

"This is a college-project prototype. Citations need human review, PDF extraction can make mistakes, and the system has not been validated on a rights-cleared real procurement benchmark."

## Recording status

The four-page sample was indexed and smoke-tested through the local embedding/Chroma/Qwen workflow. It returned the AoN expansion with PDF page 2, the supplier count with PDF page 3, and abstained when asked which supplier won.

This file is a script only. No screen recording or hosted demo link has been created by this project workspace.
