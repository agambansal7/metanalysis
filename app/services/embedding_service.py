"""
OpenAI embedding service for semantic similarity and duplicate detection.
"""

import asyncio
import logging
from typing import List, Optional, Tuple

import numpy as np
from openai import OpenAI

from app.config import get_settings

logger = logging.getLogger(__name__)


class EmbeddingService:
    """Service for generating and comparing text embeddings."""

    def __init__(self):
        settings = get_settings()
        self.client = OpenAI(api_key=settings.openai_api_key)
        self.model = settings.embedding_model
        self.dimensions = settings.embedding_dimensions
        self.requests_per_minute = settings.openai_requests_per_minute
        self._request_count = 0
        self._last_reset = 0
        try:
            loop = asyncio.get_running_loop()
            self._last_reset = loop.time()
        except RuntimeError:
            # No running event loop
            pass

    async def _rate_limit(self):
        """Implement rate limiting."""
        now = asyncio.get_event_loop().time()

        # Reset counter every minute
        if now - self._last_reset >= 60:
            self._request_count = 0
            self._last_reset = now

        # Wait if at limit
        if self._request_count >= self.requests_per_minute:
            wait_time = 60 - (now - self._last_reset)
            if wait_time > 0:
                logger.info(f"Rate limit reached, waiting {wait_time:.1f}s")
                await asyncio.sleep(wait_time)
                self._request_count = 0
                self._last_reset = asyncio.get_event_loop().time()

        self._request_count += 1

    def get_embedding(self, text: str) -> List[float]:
        """
        Get embedding for a single text (synchronous).

        Args:
            text: Text to embed

        Returns:
            List of floats representing the embedding
        """
        if not text or not text.strip():
            return [0.0] * self.dimensions

        # Truncate text if too long (roughly 8000 tokens ~ 32000 chars)
        if len(text) > 30000:
            text = text[:30000]

        try:
            response = self.client.embeddings.create(
                model=self.model,
                input=text,
            )
            return response.data[0].embedding

        except Exception as e:
            logger.error(f"Error getting embedding: {e}")
            return [0.0] * self.dimensions

    async def get_embedding_async(self, text: str) -> List[float]:
        """
        Get embedding for a single text (async with rate limiting).

        Args:
            text: Text to embed

        Returns:
            List of floats representing the embedding
        """
        await self._rate_limit()
        return self.get_embedding(text)

    async def get_embeddings_batch(
        self,
        texts: List[str],
        batch_size: int = 100,
    ) -> List[List[float]]:
        """
        Get embeddings for multiple texts in batches.

        Args:
            texts: List of texts to embed
            batch_size: Number of texts per API call

        Returns:
            List of embeddings
        """
        all_embeddings = []

        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]

            # Clean texts
            cleaned_batch = []
            for text in batch:
                if text and text.strip():
                    # Truncate if needed
                    if len(text) > 30000:
                        text = text[:30000]
                    cleaned_batch.append(text)
                else:
                    cleaned_batch.append("empty")

            await self._rate_limit()

            try:
                response = self.client.embeddings.create(
                    model=self.model,
                    input=cleaned_batch,
                )

                batch_embeddings = [data.embedding for data in response.data]
                all_embeddings.extend(batch_embeddings)

                logger.info(f"Generated embeddings {i + len(batch)}/{len(texts)}")

            except Exception as e:
                logger.error(f"Error in batch embedding: {e}")
                # Return zero embeddings for failed batch
                all_embeddings.extend([[0.0] * self.dimensions] * len(batch))

        return all_embeddings

    @staticmethod
    def cosine_similarity(vec1: List[float], vec2: List[float]) -> float:
        """
        Calculate cosine similarity between two vectors.

        Args:
            vec1: First embedding vector
            vec2: Second embedding vector

        Returns:
            Cosine similarity score (0 to 1)
        """
        if not vec1 or not vec2:
            return 0.0

        a = np.array(vec1)
        b = np.array(vec2)

        # Handle zero vectors
        norm_a = np.linalg.norm(a)
        norm_b = np.linalg.norm(b)

        if norm_a == 0 or norm_b == 0:
            return 0.0

        return float(np.dot(a, b) / (norm_a * norm_b))

    async def rank_by_similarity(
        self,
        query: str,
        documents: List[str],
        return_scores: bool = True,
    ) -> List[Tuple[int, float]]:
        """
        Rank documents by similarity to a query.

        Args:
            query: Query text (e.g., research question)
            documents: List of document texts (e.g., abstracts)
            return_scores: Whether to return similarity scores

        Returns:
            List of (document_index, similarity_score) sorted by score descending
        """
        # Get query embedding
        query_embedding = await self.get_embedding_async(query)

        # Get document embeddings
        doc_embeddings = await self.get_embeddings_batch(documents)

        # Calculate similarities
        similarities = []
        for i, doc_embedding in enumerate(doc_embeddings):
            score = self.cosine_similarity(query_embedding, doc_embedding)
            similarities.append((i, score))

        # Sort by similarity (descending)
        similarities.sort(key=lambda x: x[1], reverse=True)

        return similarities

    async def find_duplicates(
        self,
        titles_abstracts: List[Tuple[str, str]],
        threshold: float = 0.95,
    ) -> List[Tuple[int, int, float]]:
        """
        Find potential duplicate articles using embedding similarity.

        Args:
            titles_abstracts: List of (title, abstract) tuples
            threshold: Similarity threshold for duplicate detection

        Returns:
            List of (index1, index2, similarity) for potential duplicates
        """
        # Combine title and abstract for embedding
        texts = [f"{title} {abstract}" for title, abstract in titles_abstracts]

        # Get embeddings
        embeddings = await self.get_embeddings_batch(texts)

        # Find duplicates
        duplicates = []
        n = len(embeddings)

        for i in range(n):
            for j in range(i + 1, n):
                similarity = self.cosine_similarity(embeddings[i], embeddings[j])
                if similarity >= threshold:
                    duplicates.append((i, j, similarity))
                    logger.debug(f"Potential duplicate found: {i} and {j} (similarity: {similarity:.3f})")

        # Sort by similarity
        duplicates.sort(key=lambda x: x[2], reverse=True)

        logger.info(f"Found {len(duplicates)} potential duplicates above threshold {threshold}")
        return duplicates

    async def cluster_articles(
        self,
        texts: List[str],
        n_clusters: int = 5,
    ) -> List[int]:
        """
        Cluster articles by embedding similarity.

        Args:
            texts: List of article texts
            n_clusters: Number of clusters

        Returns:
            List of cluster assignments
        """
        from sklearn.cluster import KMeans

        embeddings = await self.get_embeddings_batch(texts)
        embeddings_array = np.array(embeddings)

        # Perform k-means clustering
        kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        clusters = kmeans.fit_predict(embeddings_array)

        return clusters.tolist()
