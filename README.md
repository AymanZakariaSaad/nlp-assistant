# Smart Faculty Assistant

A web application that answers student questions for the Faculty of Computers and Information, Port Said University. Answers are grounded in the faculty's official regulations and news, which are collected from [himc.psu.edu.eg](https://himc.psu.edu.eg). Every answer cites its source, and the assistant says so when the information is not in its data.

**Live demo:** [nlp-assistant-production.up.railway.app](https://nlp-assistant-production.up.railway.app)

## Screenshots

<!-- Add screenshots here -->

| Home | Answer with sources |
| --- | --- |
| ![Home page](docs/screenshots/home.png) | ![Answer with sources](docs/screenshots/answer.png) |

## Features

- Answers student questions from the faculty regulations and recent news
- Cites the source after each piece of information in the answer
- Says when a question cannot be answered from the available data instead of guessing
- Retrieval-augmented generation (RAG) pipeline using a Chroma vector database
- Simple single-page web interface
- Evaluation script for measuring answer quality
- Containerized with Docker and deployed on Railway

## How It Works

1. **Indexing (`embeddings.py`):** The regulation and news text is split into chunks. Each chunk is converted to an embedding with `gemini-embedding-001` and stored in a Chroma database in `chroma_db/`. The current index contains **416 chunks**.
2. **Retrieval (`rag.py`):** The user's question is embedded, and the closest chunks are fetched from `chroma_db/`.
3. **Generation (`rag.py`):** The retrieved chunks are sent to the language model with instructions to answer only from those chunks, cite the source after each fact, and state that the answer was not found if the chunks do not contain it.
4. **Serving (`app.py`):** A Flask app exposes the interface and the question endpoint.

## Project Structure

```
.
├── app.py              # Flask application (web server and routes)
├── rag.py              # Retrieval and answer generation
├── embeddings.py       # Builds the Chroma index from the data files
├── eval.py             # Evaluation script for answer quality
├── regulations.json    # Faculty regulations data
├── news.json           # Faculty news data
├── templates/
│   └── index.html      # Single-page interface
├── static/             # CSS and frontend assets
├── chroma_db/          # Persisted vector index
├── Dockerfile          # Container build for deployment
└── requirements.txt
```

## Requirements

- Python 3.10 or newer
- A Google Gemini API key with access to `gemini-embedding-001` and the chat model
- Docker (optional, for containerized runs)

## Local Setup

1. **Clone the repository**

   ```bash
   git clone <your-repo-url>
   cd <repo-folder>
   ```

2. **Create and activate a virtual environment**

   ```bash
   python -m venv venv
   source venv/bin/activate        # Linux/macOS
   venv\Scripts\activate           # Windows
   ```

3. **Install dependencies**

   ```bash
   pip install -r requirements.txt
   ```

4. **Set your API key**

   ```bash
   export GEMINI_API_KEY="your-api-key"        # Linux/macOS
   set GEMINI_API_KEY=your-api-key             # Windows
   ```

5. **Build the vector index** (skip this step if `chroma_db/` is already populated)

   ```bash
   python embeddings.py
   ```

6. **Run the application**

   ```bash
   python app.py
   ```

   Then open the address shown in the terminal, usually `http://127.0.0.1:5000`.

## Running with Docker

```bash
docker build -t smart-faculty-assistant .
docker run -p 5000:5000 -e GEMINI_API_KEY="your-api-key" smart-faculty-assistant
```

## Evaluation

To measure answer quality, run:

```bash
python eval.py
```

## Deployment

The app is deployed on Railway using the included `Dockerfile`. Set `GEMINI_API_KEY` as an environment variable in the Railway project settings.

## Tech Stack

- **Backend:** Python, Flask
- **Retrieval:** Chroma vector database, Gemini embeddings (`gemini-embedding-001`)
- **Frontend:** HTML, CSS
- **Deployment:** Docker, Railway

## Data Sources

- Faculty regulations and news collected from [himc.psu.edu.eg](https://himc.psu.edu.eg)

## License

<!-- Add license information -->