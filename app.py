"""AI Customer Support Widget - Gradio chat interface."""

import os

import gradio as gr

from backend.llm import chat_stream_generator
from backend.rag import init_rag


def chat(message: str, history: list):
    """Gradio chat handler - yields streaming response chunks."""
    for chunk in chat_stream_generator(message, history):
        yield chunk


def main():
    # Initialize RAG on startup (load faq.txt, chunk, embed, store in ChromaDB)
    init_rag()

    demo = gr.ChatInterface(
        fn=chat,
        title="Customer Support",
        description="Ask about orders, returns, shipping, warranty, payment, or support policies.",
    )
    demo.launch(server_name=os.getenv("GRADIO_SERVER_NAME", "127.0.0.1"))


if __name__ == "__main__":
    main()
