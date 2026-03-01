"""LLM module: Gemini client, streaming, function calling, and RAG integration."""

import os

from dotenv import load_dotenv
from google import genai
from google.genai import types

from backend.rag import query_rag
from backend.tools import get_order_status

load_dotenv()

_client = None


def _get_client():
    """Lazy-initialize the Gemini client."""
    global _client
    if _client is None:
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise ValueError("GEMINI_API_KEY not set in .env")
        _client = genai.Client(api_key=api_key)
    return _client


SYSTEM_INSTRUCTION = """You are a helpful customer support agent for an e-commerce company.
You can answer questions about company policies (returns, shipping, warranty, payment, support) using the provided knowledge base context.
You can also look up order status using the get_order_status tool when customers ask about their orders.
Always be polite, concise, and helpful. Use the retrieved context to answer policy questions accurately.
When a customer refers to "my order" or "it" in a follow-up, use the order number from the conversation history."""


def _build_contents(history: list, user_message: str) -> list:
    """Convert Gradio history + new message to google-genai Content list.

    Gradio may pass history as:
    - OpenAI-style: [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]
    - Tuple-style: [["user_msg", "assistant_msg"], ...]
    """
    contents = []
    for item in history:
        if isinstance(item, dict):
            role = item.get("role", "user")
            content = item.get("content", "")
            if content:
                genai_role = "model" if role == "assistant" else "user"
                contents.append(
                    types.Content(
                        role=genai_role,
                        parts=[types.Part.from_text(text=content)],
                    )
                )
        elif isinstance(item, (list, tuple)) and len(item) >= 2:
            user_msg, assistant_msg = item[0], item[1]
            if user_msg:
                contents.append(
                    types.Content(
                        role="user",
                        parts=[types.Part.from_text(text=user_msg)],
                    )
                )
            if assistant_msg:
                contents.append(
                    types.Content(
                        role="model",
                        parts=[types.Part.from_text(text=assistant_msg)],
                    )
                )
    contents.append(
        types.Content(
            role="user",
            parts=[types.Part.from_text(text=user_message)],
        )
    )
    return contents


def chat_stream_generator(message: str, history: list):
    """Generator that yields response chunks for Gradio streaming."""
    # Retrieve RAG context for policy-related questions
    rag_context = query_rag(message)

    # Build context-enhanced user message if we have RAG results
    user_content = message
    if rag_context:
        user_content = f"""Use the following knowledge base context to answer the customer's question. If the context doesn't contain relevant information, say so politely.

Knowledge base context:
{rag_context}

Customer question: {message}"""

    contents = _build_contents(history, user_content)
    config = types.GenerateContentConfig(
        system_instruction=SYSTEM_INSTRUCTION,
        tools=[get_order_status],
    )

    accumulated = ""
    try:
        client = _get_client()
        for chunk in client.models.generate_content_stream(
            model="gemini-2.0-flash-lite",
            contents=contents,
            config=config,
        ):
            if chunk.text:
                accumulated += chunk.text
                yield accumulated
    except Exception as e:
        yield f"I apologize, but I encountered an error: {str(e)}. Please try again."
