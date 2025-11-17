"""Streamlit web UI for the RAG question-answering system."""

import os
import sys
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

from src.utils import setup_logging, format_sources
from src.rag_pipeline import RAGPipeline

# Load environment variables
load_dotenv()

# Setup logging
logger = setup_logging()

# Page config
st.set_page_config(
    page_title="RAG Q&A System",
    page_icon="🤖",
    layout="wide"
)


@st.cache_resource
def initialize_pipeline(provider: str, rebuild_index: bool = False):
    """Initialize and cache the RAG pipeline."""
    try:
        pipeline = RAGPipeline(provider=provider)
        pipeline.initialize(rebuild_index=rebuild_index)
        return pipeline, None
    except Exception as e:
        logger.error(f"Failed to initialize pipeline: {e}", exc_info=True)
        return None, str(e)


def main():
    """Main Streamlit app."""
    st.title("🤖 RAG Question-Answering System")
    st.markdown("Ask questions about machine learning topics from the knowledge base.")
    
    # Sidebar for configuration
    with st.sidebar:
        st.header("Configuration")
        
        rebuild_index = st.checkbox(
            "Rebuild Index",
            value=False,
            help="Force rebuild of the vector store index"
        )
        
        st.markdown("---")
        st.markdown("### About")
        st.markdown("""
        This RAG system uses:
        - **LangChain** for document processing
        - **FAISS** for vector search
        - **OpenAI** for embeddings and generation
        - **Conversation Memory** for follow-up questions
        """)
        
        st.markdown("### Features")
        st.markdown("""
        - ✅ Follow-up question support
        - ✅ Source citations
        - ✅ Out-of-context detection
        - ✅ Conversation memory
        """)
        
        st.markdown("---")
        st.markdown("**by Palak Kothari**")
    
    # Initialize pipeline (OpenAI only)
    pipeline, error = initialize_pipeline("openai", rebuild_index)
    
    if error:
        st.error(f"Failed to initialize pipeline: {error}")
        st.info("Please check your API keys in the .env file")
        return
    
    # Main interface
    st.header("Ask a Question")
    
    # Info about follow-up questions
    st.info("💡 **Tip**: The system remembers conversation context! You can ask follow-up questions like 'Tell me more about that' or 'What are the types?' after your first question.")
    
    # Initialize chat history
    if "messages" not in st.session_state:
        st.session_state.messages = []
    
    # Display chat history
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if "sources" in message and message["sources"]:
                with st.expander("View Sources"):
                    st.text(message["sources"])
    
    # Question input
    if question := st.chat_input("Enter your question here..."):
        # Add user message to history
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)
        
        # Get answer
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    # ConversationalRetrievalChain handles memory automatically
                    result = pipeline.query(question)
                    answer = result["answer"]
                    sources = format_sources(result["source_documents"])
                    
                    st.markdown(answer)
                    
                    # Only show sources if they exist
                    if result["source_documents"]:
                        with st.expander("View Sources"):
                            st.text(sources)
                    
                    # Add assistant response to history
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": answer,
                        "sources": sources if result["source_documents"] else None
                    })
                
                except ValueError as e:
                    # API key or configuration errors
                    error_msg = f"Configuration Error: {str(e)}"
                    st.error(error_msg)
                    st.info("Please check your API keys in the .env file")
                    logger.error(f"Configuration error: {e}", exc_info=True)
                
                except Exception as e:
                    # General errors
                    error_msg = f"Error processing question: {str(e)}"
                    st.error(error_msg)
                    logger.error(f"Error processing question: {e}", exc_info=True)
    
    # Clear chat button
    if st.session_state.messages:
        col1, col2 = st.columns(2)
        with col1:
            if st.button("Clear Chat History"):
                st.session_state.messages = []
                # Clear conversation memory in pipeline
                try:
                    pipeline.clear_memory()
                    logger.info("Chat history and memory cleared")
                except Exception as e:
                    logger.warning(f"Error clearing memory: {e}")
                st.rerun()
        
        with col2:
            if st.button("Clear Memory Only"):
                # Clear memory but keep UI history
                try:
                    pipeline.clear_memory()
                    st.success("Conversation memory cleared. Chat history preserved.")
                    logger.info("Memory cleared, chat history preserved")
                except Exception as e:
                    st.error(f"Error clearing memory: {e}")
                    logger.error(f"Error clearing memory: {e}", exc_info=True)


if __name__ == "__main__":
    main()

