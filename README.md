# AI Study Assistant

Turn PDFs and study documents into source-linked notes, document Q&A, flashcards, and practice quizzes. Built with Python, Streamlit, and scikit-learn. The included demo runs locally without an API key.

## Quick start

Install Python 3.10 or newer, then clone the repository:

```bash
git clone https://github.com/phatdat220707/ai-study-assistant.git
cd ai-study-assistant
```

**Windows (PowerShell)**

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

**macOS and Linux**

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m streamlit run app.py
```

## Two-minute demo

1. Open [localhost:8501](http://localhost:8501) and select **Load sample documents**. The app loads a three-page PDF and a Markdown practice plan.
2. Under **Study notes**, enter `distributes` as the focus topic and select **Generate notes**. Open **Inspect a source passage** and select `[T1.2]` to check the excerpt on PDF page 2.
3. Select **Download notes** to save a Markdown copy with a list of cited sources.
4. Under **Quiz**, generate and grade a quiz. Open a question to compare your answer with the source explanation. The score remains available while you generate new notes.

## How it works

- **Ingestion.** The app extracts text from PDF, DOCX, TXT, and Markdown. It keeps the existing document set when an upload contains a file it cannot process.
- **Retrieval.** A per-session TF-IDF index ranks passages by keyword similarity. Each passage has a document-specific citation such as `[T1.2]`. PDF citations use the physical page number, including blank pages.
- **Local mode.** Q&A returns relevant excerpts, notes select sentences from the source, and quizzes use fill-in-the-blank questions. Local mode runs without a model or API key.
- **Optional OpenAI mode.** Enter your own key under **Connect OpenAI**, then choose **Apply for this session**. The app sends source text to the Responses API and checks that citations in generated notes refer to supplied passages. Review the passages to verify the substance of generated claims.

## Data and limits

Each upload batch supports up to five files, 10 MB, and 60,000 text characters in total. Scanned PDFs require OCR before upload. Short documents can yield fewer quiz questions than requested.

Documents, results, and API credentials are held in session memory. **Reset session** clears them. With OpenAI enabled, the application sends relevant text to OpenAI using `store=False`. Provider retention policies and API charges still apply. The demo is designed to run locally.

## Code map

| File | Responsibility |
| --- | --- |
| [app.py](app.py) | Streamlit UI, session state, and quiz grading |
| [src/document_processor.py](src/document_processor.py) | Upload limits and document text extraction |
| [src/rag_engine.py](src/rag_engine.py) | TF-IDF retrieval, source citations, and optional OpenAI generation |
| [demo/](demo/) | Sample materials for the local demo |

## Tests

With the project virtual environment active, run:

```bash
python -B -m unittest discover -s tests -v
```

The suite covers the sample-document flow using Streamlit AppTest, PDF page citations, duplicate filenames, quiz grading, and session reset. OpenAI calls are mocked in tests.

## Offline retrieval evaluation

Run this baseline from the repository root. It scores the existing TF-IDF retriever on the bundled PDF and practice plan without using an API key.

```bash
python -B -m tools.evaluate_retrieval
```

The [evaluation cases](evals/retrieval_cases.json) contain 16 questions with an expected source and supporting sentence, plus four questions the documents cannot answer. A hit must include the labeled evidence in the correct file and, for the PDF, on the correct page.

| Check | Baseline |
| --- | ---: |
| Correct evidence ranked first | 15/16 |
| Correct evidence in the top three | 16/16 |
| Out-of-corpus questions that still retrieved a passage | 3/4 |

For the paraphrase about explaining an idea without looking at the material, the Monday practice plan ranked above the PDF passage about closed-book explanations. For the final-exam-date question, the retriever still returned the practice plan even though it contains no exam date. The current scorer keeps any positive lexical match, so a retrieved passage can be irrelevant to the question. These results cover four passages from the bundled examples and measure retrieval only.
