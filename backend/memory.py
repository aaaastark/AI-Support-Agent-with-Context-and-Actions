"""Chat history management for the support agent."""

# Gradio passes history as list of [user_msg, assistant_msg].
# The LLM module converts this to Gemini format internally.
# This module is reserved for future extensions (e.g., persistence, summarization).
