#!/usr/bin/env python3
"""CLI interface for the RAG question-answering system."""

import argparse
import sys
from pathlib import Path

from dotenv import load_dotenv

from src.utils import setup_logging, format_sources
from src.rag_pipeline import RAGPipeline

# Load environment variables
load_dotenv()

# Setup logging
logger = setup_logging()


def main():
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(
        description="RAG Question-Answering System - CLI Interface",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Interactive mode
  python cli.py --model openai
  
  # Single question
  python cli.py --question "What is machine learning?" --model openai
  
  # Rebuild index
  python cli.py --rebuild-index --model gemini
        """
    )
    
    parser.add_argument(
        "--question", "-q",
        type=str,
        help="Question to ask (if not provided, enters interactive mode)"
    )
    
    parser.add_argument(
        "--model", "-m",
        type=str,
        choices=["openai", "gemini"],
        default="openai",
        help="LLM provider to use (default: openai)"
    )
    
    parser.add_argument(
        "--rebuild-index",
        action="store_true",
        help="Force rebuild of the vector store index"
    )
    
    parser.add_argument(
        "--data-dir",
        type=str,
        default="data",
        help="Directory containing documents (default: data)"
    )
    
    args = parser.parse_args()
    
    try:
        # Initialize pipeline
        logger.info(f"Initializing RAG pipeline with {args.model}")
        pipeline = RAGPipeline(provider=args.model)
        pipeline.initialize(
            data_dir=args.data_dir,
            rebuild_index=args.rebuild_index
        )
        
        # Single question mode
        if args.question:
            result = pipeline.query(args.question)
            print("\n" + "="*70)
            print("ANSWER:")
            print("="*70)
            print(result["answer"])
            print("\n" + "="*70)
            print("SOURCES:")
            print("="*70)
            print(format_sources(result["source_documents"]))
            print("="*70 + "\n")
        
        # Interactive mode
        else:
            print("\n" + "="*70)
            print("RAG Question-Answering System")
            print(f"Model: {args.model.upper()}")
            print("="*70)
            print("Enter your questions (type 'quit' or 'exit' to stop)")
            print("Note: Follow-up questions are supported - the system remembers conversation context\n")
            
            while True:
                try:
                    question = input("Question: ").strip()
                    
                    if question.lower() in ["quit", "exit", "q"]:
                        print("\nGoodbye!")
                        break
                    
                    if question.lower() == "clear":
                        pipeline.clear_memory()
                        print("\nConversation memory cleared.\n")
                        continue
                    
                    if not question:
                        continue
                    
                    result = pipeline.query(question)
                    
                    print("\n" + "-"*70)
                    print("ANSWER:")
                    print("-"*70)
                    print(result["answer"])
                    print("\n" + "-"*70)
                    print("SOURCES:")
                    print("-"*70)
                    print(format_sources(result["source_documents"]))
                    print("-"*70 + "\n")
                
                except KeyboardInterrupt:
                    print("\n\nGoodbye!")
                    break
                except ValueError as e:
                    logger.error(f"Configuration error: {e}", exc_info=True)
                    print(f"\nConfiguration Error: {e}")
                    print("Please check your API keys in the .env file\n")
                except Exception as e:
                    logger.error(f"Error processing question: {e}", exc_info=True)
                    print(f"\nError: {e}\n")
    
    except Exception as e:
        logger.error(f"Fatal error: {e}", exc_info=True)
        print(f"\nError: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()

