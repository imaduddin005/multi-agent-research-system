# Multi-Agent Research System

A multi-agent AI pipeline that researches any topic end-to-end: searches the web, scrapes the most relevant source, writes a structured report, and critiques its own output. Built with LangChain, Google Gemini, Tavily, and Streamlit.

## How it works

The pipeline runs four agents/chains in sequence, each handing its output to the next:

1. **Search Agent** - uses the Tavily API to find recent, relevant sources on the given topic.
2. **Reader Agent** - picks the most trustworthy URL from the search results and scrapes it. Supports both regular web pages (via BeautifulSoup) and PDFs (via pypdf), including automatically following arXiv abstract pages to the full paper PDF. If a scrape fails, it falls back to the next-best URL instead of giving up.
3. **Writer Chain** - drafts a structured research report (Introduction, Key Findings, Conclusion, Sources) grounded in the raw search results and scraped content.
4. **Critic Chain** - reviews the report and returns a score out of 10 with strengths, weaknesses, and a one-line verdict.

Every tool call is logged so you can verify the agents are actually grounding their answers in real scraped/searched content rather than relying on the model's own memory.

## Project structure

```
.
├── tools.py          # web_search and scrape_webpage tools (Tavily + BeautifulSoup/pypdf)
├── agents.py         # Search agent, Reader agent, Writer chain, Critic chain
├── pipeline.py       # Orchestrates the full pipeline, CLI entry point
├── App.py            # Streamlit UI
├── requirements.txt  # Python dependencies
├── .env.example      # Template for required API keys
└── .gitignore
```

## Setup

### 1. Clone and create a virtual environment

```bash
git clone https://github.com/imaduddin005/<your-repo-name>.git
cd <your-repo-name>
python -m venv .venv
.venv\Scripts\Activate      # Windows
# source .venv/bin/activate # macOS/Linux
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Add your API keys

Copy `.env.example` to `.env` and fill in your real keys:

```bash
cp .env.example .env
```

```
TAVILY_API_KEY=your_tavily_api_key_here
GOOGLE_API_KEY=your_google_api_key_here
```

- Get a Tavily API key at [tavily.com](https://tavily.com)
- Get a Google Gemini API key at [aistudio.google.com](https://aistudio.google.com/app/apikey)

**Never commit your `.env` file.** It's already excluded via `.gitignore`.

## Usage

### Run from the command line

```bash
python pipeline.py
```

You'll be prompted to enter a research topic, and the pipeline will print its progress through all four steps in the terminal.

### Run the Streamlit UI

```bash
streamlit run App.py
```

Opens a browser interface where you can enter a topic and view the formatted report, critic feedback, and raw research data.

## Notes

- The Gemini free tier has a daily request quota (e.g. 20 requests/day on `gemini-2.5-flash-lite`). Each pipeline run uses several requests across all four agents/chains, so heavy testing can exhaust the quota - see [Gemini API rate limits](https://ai.google.dev/gemini-api/docs/rate-limits) for current limits or to enable billing.
- `scrape_webpage` automatically detects PDFs and arXiv abstract pages, redirecting the latter to the full PDF for deeper content extraction.
