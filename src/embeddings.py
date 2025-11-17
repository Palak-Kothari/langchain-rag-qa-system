"""Embedding model setup for OpenAI and Gemini."""

import logging
import os
from typing import Optional

from langchain_openai import OpenAIEmbeddings
from langchain_google_genai import GoogleGenerativeAIEmbeddings

from src.utils import validate_api_key

logger = logging.getLogger(__name__)


def get_embeddings(provider: str = "openai"):
    """
    Get embedding model based on provider.
    
    Args:
        provider: Either 'openai' or 'gemini'
        
    Returns:
        Embeddings instance
    """
    validate_api_key(provider)
    
    provider_lower = provider.lower()
    
    if provider_lower == "openai":
        logger.info("Initializing OpenAI embeddings")
        return OpenAIEmbeddings(
            model="text-embedding-3-small",
            openai_api_key=os.getenv("OPENAI_API_KEY")
        )
    elif provider_lower == "gemini":
        logger.info("Initializing Google Gemini embeddings")
        return GoogleGenerativeAIEmbeddings(
            model="models/embedding-001",
            google_api_key=os.getenv("GOOGLE_API_KEY")
        )
    else:
        raise ValueError(f"Unknown provider: {provider}. Use 'openai' or 'gemini'.")

