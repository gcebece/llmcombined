"""
SBERT-based Q-matrix generation for concept-question mapping.
Uses sentence transformers to create semantic embeddings and optimize Q-matrix.
"""

import numpy as np
import pandas as pd
from typing import List, Dict, Tuple, Optional
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.cluster import KMeans
import logging

class SBERTQMatrixGenerator:
    def __init__(self, model_name: str = "all-MiniLM-L6-v2", similarity_threshold: float = 0.3):
        """
        Initialize SBERT Q-matrix generator.
        
        Args:
            model_name: Name of the sentence transformer model
            similarity_threshold: Minimum similarity score for concept-question mapping
        """
        self.model_name = model_name
        self.similarity_threshold = similarity_threshold
        self.logger = logging.getLogger(__name__)
        
        try:
            self.model = SentenceTransformer(model_name)
            self.logger.info(f"Loaded SBERT model: {model_name}")
        except Exception as e:
            self.logger.error(f"Failed to load SBERT model: {e}")
            self.model = None
    
    def create_concept_universe(self, concept_lists: Dict[str, List[str]]) -> List[str]:
        """
        Create a unified concept universe from all extracted concepts.
        
        Args:
            concept_lists: Dictionary mapping question IDs to concept lists
            
        Returns:
            List of unique concepts across all questions
        """
        all_concepts = []
        for concepts in concept_lists.values():
            all_concepts.extend(concepts)
        
        # Remove duplicates and sort
        unique_concepts = list(set(all_concepts))
        unique_concepts.sort()
        
        self.logger.info(f"Created concept universe with {len(unique_concepts)} unique concepts")
        return unique_concepts
    
    def generate_embeddings(self, texts: List[str]) -> np.ndarray:
        """Generate SBERT embeddings for a list of texts."""
        if self.model is None:
            # Fallback: return random embeddings
            self.logger.warning("SBERT model not available, using random embeddings")
            return np.random.rand(len(texts), 384)
        
        try:
            embeddings = self.model.encode(texts, convert_to_tensor=False)
            return np.array(embeddings)
        except Exception as e:
            self.logger.error(f"Error generating embeddings: {e}")
            return np.random.rand(len(texts), 384)
    
    def create_raw_qmatrix(self, questions: List[str], concepts: List[str], 
                          concept_lists: Dict[str, List[str]]) -> pd.DataFrame:
        """
        Create raw Q-matrix based on direct concept-question mappings.
        
        Args:
            questions: List of questions
            concepts: List of all unique concepts
            concept_lists: Dictionary mapping question IDs to concept lists
            
        Returns:
            Raw Q-matrix as DataFrame
        """
        q_matrix = np.zeros((len(questions), len(concepts)))
        
        for i, question_id in enumerate(concept_lists.keys()):
            question_concepts = concept_lists[question_id]
            for concept in question_concepts:
                if concept in concepts:
                    j = concepts.index(concept)
                    q_matrix[i, j] = 1
        
        df = pd.DataFrame(q_matrix, columns=concepts)
        df.index = list(concept_lists.keys())
        
        self.logger.info(f"Created raw Q-matrix: {df.shape}")
        return df
    
    def optimize_qmatrix_with_sbert(self, questions: List[str], concepts: List[str], 
                                   raw_qmatrix: pd.DataFrame) -> pd.DataFrame:
        """
        Optimize Q-matrix using SBERT semantic similarity.
        
        Args:
            questions: List of questions
            concepts: List of concepts
            raw_qmatrix: Raw Q-matrix from direct mappings
            
        Returns:
            Optimized Q-matrix with similarity-based adjustments
        """
        if self.model is None:
            self.logger.warning("SBERT model not available, returning raw Q-matrix")
            return raw_qmatrix
        
        # Generate embeddings
        question_embeddings = self.generate_embeddings(questions)
        concept_embeddings = self.generate_embeddings(concepts)
        
        # Calculate similarity matrix
        similarity_matrix = cosine_similarity(question_embeddings, concept_embeddings)
        
        # Create optimized Q-matrix
        optimized_qmatrix = raw_qmatrix.copy()
        
        for i, question_id in enumerate(raw_qmatrix.index):
            for j, concept in enumerate(concepts):
                similarity_score = similarity_matrix[i, j]
                
                # If similarity is high but not in raw matrix, add it
                if similarity_score > self.similarity_threshold and raw_qmatrix.iloc[i, j] == 0:
                    optimized_qmatrix.iloc[i, j] = similarity_score
                
                # If in raw matrix, use weighted combination
                elif raw_qmatrix.iloc[i, j] == 1:
                    optimized_qmatrix.iloc[i, j] = 0.7 + 0.3 * similarity_score
        
        self.logger.info(f"Optimized Q-matrix using SBERT similarities")
        return optimized_qmatrix
    
    def reduce_concept_dimensionality(self, concepts: List[str], embeddings: np.ndarray, 
                                    n_clusters: int = None) -> Tuple[List[str], np.ndarray]:
        """
        Reduce concept dimensionality using clustering.
        
        Args:
            concepts: List of concepts
            embeddings: Concept embeddings
            n_clusters: Number of clusters (auto-determined if None)
            
        Returns:
            Tuple of (clustered_concepts, cluster_mapping)
        """
        if n_clusters is None:
            # Auto-determine number of clusters (rule of thumb: sqrt(n_concepts))
            n_clusters = max(2, int(np.sqrt(len(concepts))))
        
        # Perform K-means clustering
        kmeans = KMeans(n_clusters=n_clusters, random_state=42)
        cluster_labels = kmeans.fit_predict(embeddings)
        
        # Create cluster representatives
        clustered_concepts = []
        cluster_mapping = np.zeros((len(concepts), n_clusters))
        
        for cluster_id in range(n_clusters):
            cluster_indices = np.where(cluster_labels == cluster_id)[0]
            cluster_concepts = [concepts[i] for i in cluster_indices]
            
            # Use the most central concept as representative
            if len(cluster_concepts) > 0:
                cluster_center = kmeans.cluster_centers_[cluster_id]
                cluster_embeddings = embeddings[cluster_indices]
                
                # Find concept closest to cluster center
                distances = np.linalg.norm(cluster_embeddings - cluster_center, axis=1)
                representative_idx = cluster_indices[np.argmin(distances)]
                representative_concept = concepts[representative_idx]
                
                clustered_concepts.append(f"cluster_{cluster_id}_{representative_concept}")
                
                # Set mapping for all concepts in this cluster
                for idx in cluster_indices:
                    cluster_mapping[idx, cluster_id] = 1
        
        self.logger.info(f"Reduced {len(concepts)} concepts to {len(clustered_concepts)} clusters")
        return clustered_concepts, cluster_mapping
    
    def generate_qmatrix_pipeline(self, questions: List[str], concept_lists: Dict[str, List[str]], 
                                 optimize: bool = True, reduce_dimensions: bool = False) -> Dict[str, pd.DataFrame]:
        """
        Complete Q-matrix generation pipeline.
        
        Args:
            questions: List of questions
            concept_lists: Dictionary mapping question IDs to concept lists
            optimize: Whether to optimize using SBERT
            reduce_dimensions: Whether to reduce concept dimensionality
            
        Returns:
            Dictionary containing different Q-matrix versions
        """
        results = {}
        
        # Step 1: Create concept universe
        concepts = self.create_concept_universe(concept_lists)
        
        # Step 2: Create raw Q-matrix
        raw_qmatrix = self.create_raw_qmatrix(questions, concepts, concept_lists)
        results['raw'] = raw_qmatrix
        
        # Step 3: Optimize with SBERT (if requested)
        if optimize:
            optimized_qmatrix = self.optimize_qmatrix_with_sbert(questions, concepts, raw_qmatrix)
            results['optimized'] = optimized_qmatrix
        
        # Step 4: Reduce dimensions (if requested)
        if reduce_dimensions:
            concept_embeddings = self.generate_embeddings(concepts)
            clustered_concepts, cluster_mapping = self.reduce_concept_dimensionality(concepts, concept_embeddings)
            
            # Transform Q-matrix to reduced space
            base_qmatrix = results.get('optimized', raw_qmatrix)
            reduced_qmatrix = np.dot(base_qmatrix.values, cluster_mapping)
            
            reduced_df = pd.DataFrame(reduced_qmatrix, columns=clustered_concepts)
            reduced_df.index = base_qmatrix.index
            results['reduced'] = reduced_df
        
        return results
    
    def analyze_qmatrix_quality(self, qmatrix: pd.DataFrame) -> Dict[str, float]:
        """
        Analyze the quality of a Q-matrix.
        
        Args:
            qmatrix: Q-matrix to analyze
            
        Returns:
            Dictionary of quality metrics
        """
        metrics = {}
        
        # Sparsity (percentage of non-zero entries)
        total_entries = qmatrix.size
        non_zero_entries = np.count_nonzero(qmatrix.values)
        metrics['sparsity'] = 1 - (non_zero_entries / total_entries)
        
        # Average concepts per question
        concepts_per_question = np.sum(qmatrix.values > 0, axis=1)
        metrics['avg_concepts_per_question'] = np.mean(concepts_per_question)
        metrics['std_concepts_per_question'] = np.std(concepts_per_question)
        
        # Average questions per concept
        questions_per_concept = np.sum(qmatrix.values > 0, axis=0)
        metrics['avg_questions_per_concept'] = np.mean(questions_per_concept)
        metrics['std_questions_per_concept'] = np.std(questions_per_concept)
        
        # Concept coverage (percentage of concepts used)
        used_concepts = np.sum(questions_per_concept > 0)
        metrics['concept_coverage'] = used_concepts / len(qmatrix.columns)
        
        return metrics
