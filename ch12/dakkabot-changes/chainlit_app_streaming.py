"""
DakkaBot - DataKrypt Developer Assistant
Chainlit Application with RAG and LangFuse Observability
"""

import os

import chainlit as cl
from dakka_bot_core import DakkaBotCore

# [ch12] guardrail_helpers sets OTEL_SDK_DISABLED=true on import, which also silences Langfuse
# (SDK v3 runs on OpenTelemetry), and its hub validators need installs that ch13 deals with.
# Off by default here; ch13 turns guards back on.
if os.getenv("ENABLE_GUARDRAILS", "false").lower() == "true":
    from guardrail_helpers import validate_user_inputs
else:
    def validate_user_inputs(text):
        return text, True

# Global bot instance
dakka_bot = DakkaBotCore()

@cl.on_chat_start
async def start():
    """Initialize DakkaBot when chat starts"""

    # Show startup message
    await cl.Message(
        content="🚀 **DakkaBot** is starting up...\n\nInitializing DataKrypt knowledge base and AI systems...",
        author="System"
    ).send()

    try:
        # Initialize the bot
        await dakka_bot.initialize()

        # Success message
        await cl.Message(
            content="""✅ **DakkaBot Ready!**

            I'm your DataKrypt developer assistant. I can help you with:

            🔐 **Encryption & Security**
            - Key rotation procedures
            - HSM management
            - Compliance setup

            🛠️ **APIs & Integration**
            - Authentication flows
            - Service configurations
            - Troubleshooting guides

            📊 **Operations & Monitoring**
            - Deployment procedures
            - Performance optimization
            - Incident response

            💼 **Compliance & Governance**
            - HIPAA, PCI DSS, SOX setup
            - Audit procedures
            - Data protection

            **Ask me anything about DataKrypt!** 🤖

            *Example: "How do I rotate encryption keys?" or "What's the HIPAA compliance setup?"*""",
            author="DakkaBot"
        ).send()

    except Exception as e:
        await cl.Message(
            content=f"❌ **Error starting DakkaBot**: {str(e)}\n\nPlease check your configuration and try again.",
            author="System"
        ).send()


@cl.on_message
async def main(message: cl.Message):
    """Handle user messages with streaming response"""

    if not dakka_bot.initialized:
        await cl.Message(
            content="❌ DakkaBot not properly initialized. Please refresh the page.",
            author="System"
        ).send()
        return

    user_query = message.content

    user_query, is_valid = validate_user_inputs(user_query)
    if not is_valid:
        await cl.Message(
            content=user_query,
            author="User"
        ).send()
        return

    # Show thinking message
    thinking_msg = cl.Message(
        content="🤔 Searching DataKrypt documentation...",
        author="DakkaBot"
    )
    await thinking_msg.send()

    try:
        # Initialize streaming response
        response_msg = cl.Message(content="", author="DakkaBot")
        sources_info = None

        # Process query with streaming
        async for chunk in dakka_bot.process_query_stream(user_query):

            if chunk["type"] == "sources":
                # Update thinking message with doc count
                thinking_msg.content = f"📚 Found {chunk['doc_count']} relevant documents. Generating response..."
                await thinking_msg.update()
                sources_info = chunk

            elif chunk["type"] == "token":
                # Remove thinking message on first token
                if thinking_msg:
                    await thinking_msg.remove()
                    thinking_msg = None

                # Stream the token
                await response_msg.stream_token(chunk["content"])

            elif chunk["type"] == "done":
                # [ch12] the author received the sources but never showed them.
                # Each source becomes a side panel; the "[1] file" names in the answer open it.
                sources = chunk["sources"]
                response_msg.elements = [
                    cl.Text(name=f"[{s['index']}] {os.path.basename(s['source'])}",
                            content=s["full_content"], display="side")
                    for s in sources
                ]
                if sources:
                    names = ", ".join(f"[{s['index']}] {os.path.basename(s['source'])}" for s in sources)
                    await response_msg.stream_token(f"\n\n**Sources:** {names}")
                await response_msg.send()
                break

            elif chunk["type"] == "error":
                # Handle error
                if thinking_msg:
                    await thinking_msg.remove()
                await cl.Message(
                    content=f"❌ **Error processing your question**: {chunk['content']}\n\nPlease try rephrasing your question or check if the DataKrypt documentation is properly loaded.",
                    author="DakkaBot"
                ).send()
                return

    except Exception as e:
        if thinking_msg:
            await thinking_msg.remove()
        await cl.Message(
            content=f"❌ **Unexpected error**: {str(e)}\n\nPlease try again.",
            author="DakkaBot"
        ).send()



if __name__ == "__main__":
    print("Use 'chainlit run chainlit_app_streaming.py' to start the application")