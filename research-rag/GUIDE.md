# Beginner's guide: build and deploy, lesson by lesson

Do one lesson at a time. Do not go on until the **Check** at the end works.

## Lesson 0: Understand the idea (10 minutes)

An AI model has not read your company's papers. **RAG** (Retrieval-Augmented Generation) means:
first *find* the right passages in your PDFs, then *give* them to the AI and say
"answer only from these, and cite them". It is an open-book exam.

| Word | Plain meaning |
|---|---|
| Chunk | A small piece of a paper (about 250 words) |
| Embedding | A list of numbers that represents the meaning of a text |
| Vector database | Storage that finds texts with similar meaning (ChromaDB) |
| BM25 | Classic keyword search |
| Reranker | A second, more careful model that re-sorts the search results |
| LLM | The AI that writes the answer (Gemini) |
| Citation grounding | Every claim points to a passage you can open |

## Lesson 1: Install the tools

1. Install **Python 3.12** from python.org. On Windows tick **"Add python.exe to PATH"**.
2. Install **VS Code** from code.visualstudio.com.
3. Unzip this project. In VS Code: File > Open Folder > `research-rag`.
4. Open a terminal: Terminal > New Terminal.

**Check:** `python --version` prints 3.12 (Mac/Linux: `python3 --version`).

## Lesson 2: Install the project

A "virtual environment" is a private box for this project's libraries.

Windows:

    python -m venv venv
    venv\Scripts\activate
    pip install -r requirements.txt

If activation is blocked, run `Set-ExecutionPolicy -Scope Process RemoteSigned` and try again.

Mac/Linux:

    python3 -m venv venv
    source venv/bin/activate
    pip install -r requirements.txt

**Check:** the terminal line starts with `(venv)` and pip ends without red errors.

## Lesson 3: Add your secrets

1. Go to aistudio.google.com and create an API key.
2. Copy `.env.example`, name the copy `.env`.
3. Fill in `GEMINI_API_KEY` and a long `APP_PASSWORD`.

> **Company warning.** On Gemini's free (unpaid) tier, Google may use what you send to improve
> its products, and people may review it. Use only **public** papers there. Before using company
> or unpublished documents, ask your supervisor and turn on billing (paid tier).

**Check:** `.env` exists and you have not shared it with anyone.

## Lesson 4: Run it

    streamlit run app.py

A browser opens at http://localhost:8501. Log in, open **Library**, upload one public PDF,
then ask a question in **Ask**. The first upload is slow because the local models download
(needs internet, a few hundred MB).

**Check:** you get an answer with `[1]`, and opening the source shows the supporting text.

## Lesson 5: Load the sample corpus

Stop the app (Ctrl+C), then:

    python -m scripts.download_corpus
    streamlit run app.py

**Check:** the Library tab lists the sample papers. If a download fails, run the command again.

## Lesson 6: Understand the code

Read the files in this order. Each one does one job.

| Order | File | Job | Try changing |
|---|---|---|---|
| 1 | `rag/config.py` | Settings | `TOP_K` |
| 2 | `rag/pdf.py` | PDF to text | |
| 3 | `rag/chunking.py` | Text to chunks | `CHUNK_WORDS` in config |
| 4 | `rag/models.py` | Embeddings, reranker | |
| 5 | `rag/store.py` | Databases and filters | |
| 6 | `rag/retrieval.py` | Search | |
| 7 | `rag/qa.py` | Prompts and citation check | the `RULES` text |
| 8 | `rag/ingest.py` | Connects upload steps | |
| 9 | `app.py` | Web page | titles, labels |

After a change, run the tests:

    pip install -r requirements-dev.txt
    pytest

**Check:** you can explain upload (pdf > chunking > store) and ask (retrieval > qa) aloud.
If you changed chunk settings, delete the `data` folder and load the papers again.

## Lesson 7: Evaluate

    python -m eval.run_eval --chunking
    python -m eval.run_eval --chunking --answers

The second command makes about 60 AI calls, so a free key may hit its limit.
Results are written to `docs/quality_report.md` (each run replaces the file).

1. Open the papers and check that the questions in `eval/benchmark.json` are fair. It is a
   **starter** set that you must verify.
2. Add 10 or more questions of your own, using the same format.
3. Check at least 10 citations by hand.
4. Fill in the "Analysis" section yourself.

**Check:** you can say which setup was best, and show one failure.

## Lesson 8: Deploy to a company server

You need an Ubuntu server (2 CPUs and 4 GB RAM is a sensible start). Ask your IT team.

1. Connect from your computer: `ssh user@SERVER_IP`
2. Install Docker: `curl -fsSL https://get.docker.com | sudo sh`
3. From your computer, copy the zip: `scp research-rag.zip user@SERVER_IP:`
4. On the server:

       sudo apt install -y unzip
       unzip research-rag.zip && cd research-rag
       cp .env.example .env && nano .env
       sudo docker compose up -d --build

5. Load the sample papers (optional):

       sudo docker compose exec app python -m scripts.download_corpus
       sudo docker compose restart app

**Private test:** on your computer run `ssh -L 8501:localhost:8501 user@SERVER_IP`, keep it
open, and visit http://localhost:8501.

**Public address with HTTPS:** ask IT to point a domain at the server and open ports 80 and 443.
Set `DOMAIN=papers.yourcompany.com` in `.env`, then:

    sudo docker compose --profile https up -d --build

**Check:** `sudo docker compose ps` shows the app as healthy and the login page opens.

### Looking after it

| Task | Command |
|---|---|
| See errors | `sudo docker compose logs -f app` |
| Update after code changes | `sudo docker compose up -d --build` |
| Stop | `sudo docker compose --profile https down` |
| Back up papers and database | `sudo docker compose cp app:/app/data ./backup` |
| Copy the quality report out | `sudo docker compose cp app:/app/docs/quality_report.md .` |

Never add `-v` to `down`: it deletes your data.

## Lesson 9: Demo (4 minutes)

1. The problem: finding facts across many papers is slow (20 s)
2. Upload a PDF and show the extracted title and authors (40 s)
3. Ask a question and open a citation (60 s)
4. Filter by year or topic (30 s)
5. Compare two papers (40 s)
6. Ask something unrelated: it says "Not found" (20 s)
7. Show the quality report and limitations (30 s)

## If something goes wrong

| Problem | Fix |
|---|---|
| `python` not found | Reinstall Python with "Add to PATH" ticked |
| `No module named ...` | Activate `venv`, then install requirements again |
| "Set APP_PASSWORD" | `.env` is missing or named `.env.txt` |
| Error 429 | Free limit reached; wait, or enable billing |
| Model not found | Change `LLM_MODEL` in `.env` to a current model name |
| "No readable text" | The PDF is a scan; it needs OCR first |
| Wrong title or year | Correct it in the Library tab |

Still stuck? Copy the **full** error message and send it to your teacher (me).
