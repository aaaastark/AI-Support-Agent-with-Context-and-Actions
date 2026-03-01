# AI Customer Support Widget

An AI-powered customer support chatbot with RAG (Retrieval-Augmented Generation), function calling for order status, conversation memory, and a streaming Gradio chat interface.

## Features

- **Knowledge Base (RAG)**: Answers policy questions using `faq.txt` (returns, shipping, warranty, payment, support)
- **Order Status Tool**: Fetches real-time order status via `get_order_status` (mock data: orders 123, 456, 789, 101, 202)
- **Chat Memory**: Maintains conversation context (e.g., "My order is 123" → "What's its status?")
- **Streaming Responses**: ChatGPT-style token-by-token streaming in the Gradio UI

## Setup

1. **Create a virtual environment** (recommended):

   ```bash
   python -m venv venv
   venv\Scripts\activate   # Windows
   # or: source venv/bin/activate   # Linux/Mac
   ```

2. **Install dependencies**:

   ```bash
   pip install --no-cache-dir -r requirements.txt
   ```

3. **Configure API key**:

   - Copy `.env.example` to `.env`
   - Add your Gemini API key from [Google AI Studio](https://aistudio.google.com/apikey)

   ```bash
   copy .env.example .env
   # Edit .env and set GEMINI_API_KEY=your_key
   ```

## Run

```bash
python app.py
```

The Gradio app will launch in your browser.

### Docker

```bash
docker compose up --build
```

The app will be available at http://localhost:7860. Ensure `.env` exists with `GEMINI_API_KEY` before running. On first run, the RAG pipeline will process `faq.txt`, chunk it, generate embeddings, and store them in ChromaDB (in `./chroma_db/`).

## Testing Scenarios

- **Policy question**: "What is your return policy?"
- **Order status**: "Where is order #123?"
- **Memory**: "My order is 456" → "What's its status?"
- **Streaming**: Responses appear progressively in the chat

## Project Structure

```
├── app.py              # Gradio UI + entry point
├── faq.txt             # Company policies (knowledge base)
├── backend/
│   ├── rag.py          # Chunking, embedding, ChromaDB
│   ├── llm.py          # Gemini client, streaming, tools
│   ├── tools.py        # get_order_status + mock orders
│   └── memory.py       # Chat history (reserved)
├── chroma_db/          # Vector store (created on first run)
├── requirements.txt
└── .env                # Your GEMINI_API_KEY (not in git)
```
