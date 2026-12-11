# CSC 8614 — TP4: Retrieval-Augmented Generation

**Name** — Mabahej Ben Hassine

## Exercise 1 — Ollama

- **1.a–1.b:** I used local Ollama on Windows. `curl.exe http://127.0.0.1:11434` returned `Ollama is running`.
- **1.c–1.f:** I used Option A, so the cluster steps do not apply.
- **1.g:** I chose `qwen2.5:3b`. It answered the test in French and mentioned flexibility, relevant information from different sources, and reduced workload. It expanded the acronym incorrectly. RAG stands for Retrieval-Augmented Generation.
- **1.h:**
  - ![Local Ollama endpoint and port from the saved output](img/q1h_ollama_endpoint.png)
  - ![French response in Ollama](img/q1h_ollama_test.png)
- **1.i:** I used `qwen3-embedding:0.6b` in all four scripts. `ollama list` showed both models.
- **1.j:** ![Installed Ollama models](img/q1j_ollama_list.png)

## Exercise 2 — Dataset and dependencies

- **2.a–2.b:** I used the `admin_pdfs/`, `emails/`, and `cache/` directories under `TP4/data/`. The administrative PDFs were `2026-05-21-TSP-DAG-RI-VF.pdf` and `2026-05-21-TSP-DAG-RS-FISE-VF.pdf`. ![PDF files](img/q2b_admin_pdfs.png)
- **2.c:** I created and activated a Conda environment called `tp4` with Python 3.12. I installed the dependencies with `python -m pip install -U -r .\TP4\requirements.txt`.
- **2.d:** I ran `python .\TP4\download_emails_imap.py` from the repository root. The script searched INBOX from 11 November 2026 using IMAP SSL. It saved **172 emails as Markdown** and skipped **0**. Its SQLite cache is under `TP4/data/cache/`.
- **2.e:**
  - ![IMAP export command and email count](img/q2e_email_export.png)
  - ![Opening an exported email file in PowerShell, redacted transcript](img/q2e_email_file_opening.png)

## Exercise 3 — Persistent indexing

- **3.a:** Each email and each PDF page are loaded as separate documents. The script records the source and document type, splits the text, and stores the embeddings in Chroma. Running the indexing script again rebuilds the index. The other scripts open the stored index.
- **3.b:** Port **11434**, embedding model `qwen3-embedding:0.6b`, chunk size **800 characters**, overlap **120 characters**.
- **3.c–3.d:** The script loaded **172 emails** and **66 PDF pages**, for **238 raw documents** and **4,315 chunks**. It wrote the persistent index to `TP4/chroma_db/`. The search scripts then opened that index.
- **3.e:** ![Indexing counts and files in the Chroma directory](img/q3e_chroma_index.png)

## Exercise 4 — Retrieval only

- **4.a–4.b:** The retrieval script returns the top **5** chunks with their source, document type, and an excerpt.
- **4.c–4.d:**

| Question | What the first three results showed | Source types and redundancy |
| --- | --- | --- |
| Quels sont les sujets de PFE proposés ? | No visible list of PFE topics. The first result was a regulation, followed by emails about interim presentations. | Four of five chunks were emails, the expected type. All five came from different files. |
| Comment valider une UE ? | Rank 1 showed FISE section 9.3 and the weighted-average rule. The printed excerpt cut off the threshold. | All five chunks came from the FISE regulation, the expected type. The results repeated the same PDF. |
| What is the date of the exam of the Language Models course? | The exam announcement was at rank 1. Its visible excerpt stopped before the date. | All five chunks were emails from different files. Three were irrelevant promotional messages. |

- **4.e:**
  - ![PFE retrieval with redacted excerpts](img/q4e_retrieval_pfe.png)
  - ![UE retrieval with source excerpts](img/q4e_retrieval_ue.png)
  - ![Exam retrieval with redacted excerpts](img/q4e_retrieval_exam.png)

## Exercise 5 — Complete RAG

- **5.a–5.b:** The script retrieves five chunks, labels them `[doc_1]`, `[doc_2]`, and so on, and sends them to `qwen2.5:3b`. The prompt asks for citations and the response `Insufficient information.` when the context lacks the answer.
- **5.c:**

| Question | Observed answer | Citation check |
| --- | --- | --- |
| PFE topics | “Insufficient information.” | The retrieved material did not show a list of topics. The model abstained. |
| Validating a UE | For common-core UEs, the model gave the weighted-average rule and stated a minimum of 10/20 overall with no ECUE below 7/20. | It cited `[doc_1]` and `[doc_2]` for these points. The printed excerpt confirms the weighted average. It cuts off before the full threshold rule. |
| Language Models exam | The model answered “Friday the 5th of February at 9:00 AM.” | `[doc_1]` is the CSC 8614 exam announcement. The visible excerpt does not confirm the date and time. |

- **5.d:** For `Quelle est la météo à Paris demain ?`, the model answered `Insufficient information.` and described what was missing. It gave no forecast. ![Saved weather test answer](img/q5d_weather_test.png)
- **5.e:**
  - ![Generated response about PFE topics](img/q5e_rag_pfe.png)
  - ![Saved UE run with citations and retrieved sources](img/q5e_rag_ue.png)
  - ![Generated exam answer with citation and retrieved sources](img/q5e_rag_exam.png)

## Exercise 6 — Evaluation

- **6.a–6.b:** `eval/questions.json` contains 12 questions. Six expect an `email` source and six expect an `admin_pdf` source.
- **6.c–6.d:** Proxy Recall@5 counts a hit when one of the five retrieved chunks has the expected document type. This checks the source category only.
- **6.e:** **11/12 = 0.92.** All six email questions and five of the six PDF questions were hits. The only miss was **q2**, which returned five emails during evaluation. The standalone search for the same question returned five PDF chunks. The cause of the difference was unclear.

| **6.f — Question** | Score out of 2 | Reason |
| --- | ---: | --- |
| q1 — PFE topics | 1 | Appropriate abstention. The answer still does not provide the requested topic list. |
| q2 — Validating a UE | 1 | Useful and cited. The visible evidence confirms the weighted average, and some detailed rules remain unverified. |
| q3 — Exam date | 1 | Direct answer with a relevant citation. The printed excerpt ends before the date and time, so I could only verify the source topic. |

| **6.g — Failure** | What happened | Likely cause | Proposed fix |
| --- | --- | --- | --- |
| q1 — PFE topics | The proxy counted a hit, but the model could not list any topics. | The search matched project-related material and the evaluation checked only the document type. | Use a known PFE announcement as the expected document and check whether the retrieved chunk contains the topic list. |
| q2 — Validating a UE | The evaluation returned five emails. The standalone run found the correct PDF at rank 1. | The cause of the difference is unclear. The evaluation run let emails fill all five slots. | Repeat both queries on the same saved index and log chunk IDs. Try a PDF-only filter for questions about regulations. |

- **6.h:**
  - ![Excerpt of questions.json](img/q6h_questions.png)
  - ![Recall@5 output and score](img/q6h_recall.png)
  - The cited UE run in **5.e** uses evaluation question **q2**.
- **6.i:** The local pipeline retrieved useful FISE rules, found the relevant exam email, and abstained on the weather question. Its main limitation was that the correct source type could still lead to an irrelevant chunk. My first improvement would be to check for the exact supporting passage in each answer and in the evaluation.
