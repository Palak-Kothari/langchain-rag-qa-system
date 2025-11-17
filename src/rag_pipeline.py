"""RAG pipeline implementation using LangChain."""

import logging
import os
from typing import Dict, Any, List, Optional

from langchain.chains import ConversationalRetrievalChain
from langchain.memory import ConversationBufferMemory
from langchain_openai import ChatOpenAI
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.prompts import PromptTemplate

from src.utils import validate_api_key
from src.vector_store import VectorStoreManager

logger = logging.getLogger(__name__)


class RAGPipeline:
    """Retrieval-Augmented Generation pipeline."""
    
    def __init__(self, provider: str = "openai", vectorstore_manager: VectorStoreManager = None):
        """
        Initialize RAG pipeline.
        
        Args:
            provider: LLM provider ('openai' or 'gemini')
            vectorstore_manager: VectorStoreManager instance
        """
        self.provider = provider.lower()
        validate_api_key(self.provider)
        
        self.llm = self._get_llm()
        self.vectorstore_manager = vectorstore_manager or VectorStoreManager(provider=self.provider)
        self.qa_chain = None
        self.memory = None
    
    def _get_llm(self):
        """Get LLM instance based on provider."""
        if self.provider == "openai":
            logger.info("Initializing OpenAI LLM (gpt-3.5-turbo)")
            return ChatOpenAI(
                model_name="gpt-3.5-turbo",
                temperature=0,
                openai_api_key=os.getenv("OPENAI_API_KEY")
            )
        elif self.provider == "gemini":
            logger.info("Initializing Google Gemini LLM")
            return ChatGoogleGenerativeAI(
                model="gemini-pro",
                temperature=0,
                google_api_key=os.getenv("GOOGLE_API_KEY")
            )
        else:
            raise ValueError(f"Unknown provider: {self.provider}")
    
    def initialize(
        self,
        data_dir: str = "data",
        rebuild_index: bool = False,
        k: int = 4
    ):
        """
        Initialize the RAG pipeline with vector store and retrieval chain.
        
        Args:
            data_dir: Directory containing documents
            rebuild_index: Force rebuild of vector index
            k: Number of documents to retrieve
        """
        logger.info("Initializing RAG pipeline")
        
        # Build or load vector store
        self.vectorstore_manager.build_index(
            data_dir=data_dir,
            force_rebuild=rebuild_index
        )
        
        # Get retriever
        retriever = self.vectorstore_manager.get_retriever(k=k)
        
        # Initialize conversation memory for follow-up questions
        self.memory = ConversationBufferMemory(
            memory_key="chat_history",
            return_messages=True,
            output_key="answer"
        )
        
        # Create custom prompt template
        prompt_template = """Use the following pieces of context to answer the question at the end. 
If the question cannot be answered using the provided context, or if the context does not contain relevant information about the question, you must respond with: "I cannot answer this question as it is not covered in the provided context or knowledge base."

Only use the context provided to give a comprehensive and accurate answer. Do not use any external knowledge.

If this is a follow-up question, use the previous conversation history to understand the context.

Context:
{context}

Question: {question}

Answer:"""
        
        PROMPT = PromptTemplate(
            template=prompt_template,
            input_variables=["context", "question"]
        )
        
        # Create Conversational Retrieval Chain for follow-up question support
        self.qa_chain = ConversationalRetrievalChain.from_llm(
            llm=self.llm,
            retriever=retriever,
            memory=self.memory,
            return_source_documents=True,
            combine_docs_chain_kwargs={"prompt": PROMPT},
            verbose=False
        )
        
        logger.info("RAG pipeline initialized successfully with conversation memory")
    
    def query(self, question: str, chat_history: Optional[List] = None) -> Dict[str, Any]:
        """
        Query the RAG pipeline with a question.
        
        Args:
            question: User question
            chat_history: Optional list of previous conversation messages for context
            
        Returns:
            Dictionary with 'answer' and 'source_documents'
        """
        if self.qa_chain is None:
            raise ValueError("Pipeline not initialized. Call initialize() first.")
        
        try:
            logger.info(f"Processing question: {question[:50]}...")
            
            # Use conversational retrieval chain which handles memory automatically
            result = self.qa_chain.invoke({"question": question})
            
            answer = result.get("answer", "")
            source_documents = result.get("source_documents", [])
            
            # Check if answer indicates it's not in context
            # Also check if we have very few or no relevant sources
            answer_lower = answer.lower()
            not_in_context_phrases = [
                "i cannot answer",
                "not covered in",
                "not in the provided context",
                "don't know",
                "cannot be answered",
                "not available in the context"
            ]
            
            # If answer explicitly says it's not in context, or if we have no sources
            if any(phrase in answer_lower for phrase in not_in_context_phrases) or len(source_documents) == 0:
                answer = "I cannot answer this question as it is not covered in the provided context or knowledge base. Please ask a question related to machine learning topics from the knowledge base."
                source_documents = []
            
            logger.info("Question processed successfully")
            return {
                "answer": answer,
                "source_documents": source_documents
            }
        
        except Exception as e:
            logger.error(f"Error processing question: {e}", exc_info=True)
            raise
    
    def clear_memory(self):
        """Clear conversation memory."""
        if self.memory:
            self.memory.clear()
            logger.info("Conversation memory cleared")

