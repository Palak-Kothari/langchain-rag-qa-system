"""Utility functions for logging and error handling."""

import logging
import os
from pathlib import Path


def setup_logging(log_level=logging.INFO):
    """Configure logging to both file and console."""
    log_dir = Path("logs")
    log_dir.mkdir(exist_ok=True)
    
    log_file = log_dir / "app.log"
    
    # Create formatter
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    
    # File handler
    file_handler = logging.FileHandler(log_file)
    file_handler.setLevel(log_level)
    file_handler.setFormatter(formatter)
    
    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(log_level)
    console_handler.setFormatter(formatter)
    
    # Root logger
    logger = logging.getLogger()
    logger.setLevel(log_level)
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    
    return logger


def validate_api_key(provider: str) -> bool:
    """Validate that required API key is set in environment."""
    if provider.lower() == "openai":
        key = os.getenv("OPENAI_API_KEY")
        if not key:
            raise ValueError(
                "OPENAI_API_KEY not found in environment. "
                "Please set it in .env file or export it."
            )
        return True
    elif provider.lower() == "gemini":
        key = os.getenv("GOOGLE_API_KEY")
        if not key:
            raise ValueError(
                "GOOGLE_API_KEY not found in environment. "
                "Please set it in .env file or export it."
            )
        return True
    else:
        raise ValueError(f"Unknown provider: {provider}. Use 'openai' or 'gemini'.")


def format_sources(source_documents) -> str:
    """Format source documents for display."""
    if not source_documents:
        return "No sources found."
    
    sources = []
    seen = set()
    for doc in source_documents:
        source = doc.metadata.get("source", "Unknown")
        # Extract just the filename
        filename = Path(source).name if source else "Unknown"
        if filename not in seen:
            sources.append(filename)
            seen.add(filename)
    
    if not sources:
        return "No sources found."
    
    return "\n".join([f"  • {src}" for src in sources])

