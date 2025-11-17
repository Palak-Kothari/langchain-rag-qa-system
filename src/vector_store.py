"""FAISS vector store management."""

import logging
from pathlib import Path
from typing import List, Optional

import faiss
from langchain.schema import Document
from langchain_community.vectorstores import FAISS
from langchain.schema.embeddings import Embeddings

from src.document_loader import load_documents, split_documents
from src.embeddings import get_embeddings

logger = logging.getLogger(__name__)


class VectorStoreManager:
    """Manages FAISS vector store creation, loading, and saving."""
    
    def __init__(self, vectorstore_dir: str = "vectorstore", provider: str = "openai"):
        """
        Initialize vector store manager.
        
        Args:
            vectorstore_dir: Directory to store FAISS index
            provider: Embedding provider ('openai' or 'gemini')
        """
        self.vectorstore_dir = Path(vectorstore_dir)
        self.vectorstore_dir.mkdir(exist_ok=True)
        self.provider = provider
        self.embeddings = get_embeddings(provider)
        self.vectorstore: Optional[FAISS] = None
    
    def build_index(
        self,
        data_dir: str = "data",
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
        force_rebuild: bool = False
    ) -> FAISS:
        """
        Build or load FAISS vector store index.
        
        Args:
            data_dir: Directory containing documents
            chunk_size: Chunk size for splitting
            chunk_overlap: Overlap between chunks
            force_rebuild: Force rebuild even if index exists
            
        Returns:
            FAISS vector store
        """
        index_path = self.vectorstore_dir / f"index_{self.provider}"
        
        # Try to load existing index
        if not force_rebuild and index_path.exists():
            try:
                logger.info(f"Loading existing vector store from {index_path}")
                self.vectorstore = FAISS.load_local(
                    str(index_path),
                    self.embeddings,
                    allow_dangerous_deserialization=True
                )
                logger.info("Vector store loaded successfully")
                return self.vectorstore
            except Exception as e:
                logger.warning(f"Failed to load existing index: {e}. Rebuilding...")
        
        # Build new index
        logger.info("Building new vector store index")
        documents = load_documents(data_dir)
        chunks = split_documents(documents, chunk_size, chunk_overlap)
        
        logger.info(f"Creating FAISS index with {len(chunks)} chunks")
        self.vectorstore = FAISS.from_documents(chunks, self.embeddings)
        
        # Save index
        self.vectorstore.save_local(str(index_path))
        logger.info(f"Vector store saved to {index_path}")
        
        return self.vectorstore
    
    def get_retriever(self, k: int = 4):
        """
        Get retriever from vector store.
        
        Args:
            k: Number of documents to retrieve
            
        Returns:
            Retriever instance
        """
        if self.vectorstore is None:
            raise ValueError("Vector store not initialized. Call build_index() first.")
        
        return self.vectorstore.as_retriever(
            search_type="similarity",
            search_kwargs={"k": k}
        )
    
    def load_index(self) -> Optional[FAISS]:
        """Load existing index if available."""
        index_path = self.vectorstore_dir / f"index_{self.provider}"
        
        if not index_path.exists():
            return None
        
        try:
            logger.info(f"Loading vector store from {index_path}")
            self.vectorstore = FAISS.load_local(
                str(index_path),
                self.embeddings,
                allow_dangerous_deserialization=True
            )
            return self.vectorstore
        except Exception as e:
            logger.error(f"Failed to load index: {e}")
            return None

