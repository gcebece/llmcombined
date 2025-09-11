"""
Normalized Concept Distance (NCD) Framework for Student Assessment.
Implements advanced cognitive diagnosis with LLM augmentation for enhanced accuracy.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Any
import logging
from scipy.spatial.distance import cosine, euclidean
from sklearn.metrics.pairwise import pairwise_distances
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import json

class NCDFramework:
    def __init__(self, n_concepts: int, n_students: int, n_items: int, 
                 distance_metric: str = 'cosine', normalization: str = 'z_score'):
        """
        Initialize NCD Framework for cognitive diagnosis.
        
        Args:
            n_concepts: Number of concepts
            n_students: Number of students
            n_items: Number of items/questions
            distance_metric: Distance metric ('cosine', 'euclidean', 'manhattan')
            normalization: Normalization method ('z_score', 'min_max', 'none')
        """
        self.n_concepts = n_concepts
        self.n_students = n_students
        self.n_items = n_items
        self.distance_metric = distance_metric
        self.normalization = normalization
        self.logger = logging.getLogger(__name__)
        
        # Core matrices
        self.student_mastery = None      # Shape: (n_students, n_concepts)
        self.concept_distances = None    # Shape: (n_concepts, n_concepts)
        self.knowledge_states = None     # Shape: (n_students, n_concepts)
        self.q_matrix = None            # Shape: (n_items, n_concepts)
        
        # NCD-specific parameters
        self.concept_embeddings = None
        self.normalized_distances = None
        self.cognitive_profiles = None
        
        # Training history
        self.training_history = []
        
    def initialize_framework(self, q_matrix: np.ndarray, concept_embeddings: np.ndarray = None):
        """
        Initialize the NCD framework with Q-matrix and concept embeddings.
        
        Args:
            q_matrix: Q-matrix defining item-concept relationships
            concept_embeddings: Pre-computed concept embeddings from SBERT
        """
        self.q_matrix = q_matrix
        
        # Initialize student mastery with small random values
        self.student_mastery = np.random.uniform(0.1, 0.9, (self.n_students, self.n_concepts))
        
        # Compute or use provided concept embeddings
        if concept_embeddings is not None:
            self.concept_embeddings = concept_embeddings
        else:
            # Create embeddings from Q-matrix if not provided
            self.concept_embeddings = self._create_concept_embeddings_from_qmatrix()
        
        # Compute normalized concept distances
        self._compute_normalized_concept_distances()
        
        self.logger.info("NCD Framework initialized successfully")
    
    def _create_concept_embeddings_from_qmatrix(self) -> np.ndarray:
        """Create concept embeddings from Q-matrix patterns."""
        # Use Q-matrix transpose as basic concept representations
        concept_vectors = self.q_matrix.T  # Shape: (n_concepts, n_items)
        
        # Add some noise to prevent identical embeddings
        noise = np.random.normal(0, 0.01, concept_vectors.shape)
        concept_vectors += noise
        
        return concept_vectors
    
    def _compute_normalized_concept_distances(self):
        """Compute normalized distances between concepts."""
        # Calculate pairwise distances between concept embeddings
        if self.distance_metric == 'cosine':
            distances = pairwise_distances(self.concept_embeddings, metric='cosine')
        elif self.distance_metric == 'euclidean':
            distances = pairwise_distances(self.concept_embeddings, metric='euclidean')
        elif self.distance_metric == 'manhattan':
            distances = pairwise_distances(self.concept_embeddings, metric='manhattan')
        else:
            raise ValueError(f"Unsupported distance metric: {self.distance_metric}")
        
        # Normalize distances
        if self.normalization == 'z_score':
            scaler = StandardScaler()
            self.normalized_distances = scaler.fit_transform(distances)
        elif self.normalization == 'min_max':
            min_dist, max_dist = distances.min(), distances.max()
            self.normalized_distances = (distances - min_dist) / (max_dist - min_dist)
        else:
            self.normalized_distances = distances
        
        self.concept_distances = self.normalized_distances
        
        self.logger.info(f"Computed normalized concept distances using {self.distance_metric} metric")
    
    def compute_knowledge_states(self, responses: np.ndarray) -> np.ndarray:
        """
        Compute student knowledge states using NCD framework.
        
        Args:
            responses: Student response matrix (n_students, n_items)
            
        Returns:
            Knowledge state matrix (n_students, n_concepts)
        """
        knowledge_states = np.zeros((self.n_students, self.n_concepts))
        
        for student_idx in range(self.n_students):
            student_responses = responses[student_idx, :]
            
            # Compute initial concept mastery from responses
            for concept_idx in range(self.n_concepts):
                # Find items that test this concept
                concept_items = np.where(self.q_matrix[:, concept_idx] > 0)[0]
                
                if len(concept_items) > 0:
                    # Calculate mastery based on performance on relevant items
                    # Ensure indices are within bounds
                    valid_items = concept_items[concept_items < len(student_responses)]
                    if len(valid_items) > 0:
                        concept_responses = student_responses[valid_items]
                        valid_responses = concept_responses[~np.isnan(concept_responses)]
                    else:
                        valid_responses = np.array([])
                    
                    if len(valid_responses) > 0:
                        base_mastery = np.mean(valid_responses)
                        
                        # Apply NCD adjustment based on concept distances
                        ncd_adjustment = self._compute_ncd_adjustment(
                            student_idx, concept_idx, student_responses
                        )
                        
                        knowledge_states[student_idx, concept_idx] = np.clip(
                            base_mastery + ncd_adjustment, 0, 1
                        )
        
        self.knowledge_states = knowledge_states
        return knowledge_states
    
    def _compute_ncd_adjustment(self, student_idx: int, concept_idx: int, 
                               student_responses: np.ndarray) -> float:
        """
        Compute NCD-based adjustment for concept mastery.
        
        Args:
            student_idx: Student index
            concept_idx: Concept index
            student_responses: Student's responses to all items
            
        Returns:
            Adjustment value for concept mastery
        """
        adjustment = 0.0
        
        # Get distances to other concepts
        concept_distances = self.concept_distances[concept_idx, :]
        
        for other_concept_idx in range(self.n_concepts):
            if other_concept_idx == concept_idx:
                continue
            
            # Find items that test the other concept
            other_concept_items = np.where(self.q_matrix[:, other_concept_idx] > 0)[0]
            
            if len(other_concept_items) > 0:
                # Ensure indices are within bounds
                valid_other_items = other_concept_items[other_concept_items < len(student_responses)]
                if len(valid_other_items) > 0:
                    other_responses = student_responses[valid_other_items]
                    valid_other_responses = other_responses[~np.isnan(other_responses)]
                else:
                    valid_other_responses = np.array([])
                
                if len(valid_other_responses) > 0:
                    other_mastery = np.mean(valid_other_responses)
                    distance = concept_distances[other_concept_idx]
                    
                    # Closer concepts should have more similar mastery levels
                    # Adjustment is proportional to inverse distance and mastery difference
                    if distance > 0:
                        weight = 1.0 / (1.0 + distance)
                        adjustment += weight * (other_mastery - 0.5) * 0.1
        
        return adjustment
    
    def analyze_student_mastery(self, student_names: List[str] = None, 
                              concept_names: List[str] = None) -> pd.DataFrame:
        """
        Analyze student mastery levels for each concept.
        
        Args:
            student_names: List of student names
            concept_names: List of concept names
            
        Returns:
            DataFrame with student mastery analysis
        """
        if student_names is None:
            student_names = [f"Student_{i}" for i in range(self.n_students)]
        
        if concept_names is None:
            concept_names = [f"Concept_{i}" for i in range(self.n_concepts)]
        
        mastery_df = pd.DataFrame(
            self.student_mastery,
            index=student_names,
            columns=concept_names
        )
        
        # Add summary statistics
        mastery_df['Overall_Mastery'] = mastery_df.mean(axis=1)
        mastery_df['Strongest_Concept'] = mastery_df.iloc[:, :-1].idxmax(axis=1)
        mastery_df['Weakest_Concept'] = mastery_df.iloc[:, :-2].idxmin(axis=1)
        
        return mastery_df
    
    def fit_ncd_model(self, responses: np.ndarray, max_iterations: int = 50, 
                      tolerance: float = 1e-4) -> Dict[str, Any]:
        """
        Fit the NCD model using iterative optimization.
        
        Args:
            responses: Student response matrix
            max_iterations: Maximum number of iterations
            tolerance: Convergence tolerance
            
        Returns:
            Training results and metrics
        """
        self.training_history = []
        prev_likelihood = float('-inf')
        
        for iteration in range(max_iterations):
            # E-step: Update knowledge states
            self.knowledge_states = self.compute_knowledge_states(responses)
            
            # M-step: Update student mastery using NCD constraints
            self._update_student_mastery_with_ncd()
            
            # Compute likelihood
            likelihood = self._compute_model_likelihood(responses)
            
            # Record metrics
            metrics = {
                'iteration': iteration,
                'likelihood': likelihood,
                'improvement': likelihood - prev_likelihood,
                'avg_mastery': np.mean(self.student_mastery),
                'mastery_variance': np.var(self.student_mastery)
            }
            self.training_history.append(metrics)
            
            # Check convergence
            if abs(likelihood - prev_likelihood) < tolerance:
                self.logger.info(f"NCD model converged after {iteration + 1} iterations")
                break
            
            prev_likelihood = likelihood
            
            if iteration % 10 == 0:
                self.logger.info(f"NCD Iteration {iteration}: Likelihood = {likelihood:.4f}")
        
        # Compute final cognitive profiles
        self.cognitive_profiles = self._compute_cognitive_profiles()
        
        return {
            'training_history': self.training_history,
            'converged': abs(likelihood - prev_likelihood) < tolerance,
            'final_likelihood': likelihood,
            'cognitive_profiles': self.cognitive_profiles
        }
    
    def _update_student_mastery_with_ncd(self):
        """Update student mastery incorporating NCD constraints."""
        # Apply smoothing based on concept distances
        smoothed_mastery = self.student_mastery.copy()
        
        for student_idx in range(self.n_students):
            for concept_idx in range(self.n_concepts):
                # Weighted average with nearby concepts
                weights = 1.0 / (1.0 + self.concept_distances[concept_idx, :])
                weights[concept_idx] = 1.0  # Self-weight
                
                weighted_mastery = np.sum(
                    weights * self.student_mastery[student_idx, :]
                ) / np.sum(weights)
                
                # Blend original and smoothed values
                alpha = 0.8  # Weight for original mastery
                smoothed_mastery[student_idx, concept_idx] = (
                    alpha * self.student_mastery[student_idx, concept_idx] +
                    (1 - alpha) * weighted_mastery
                )
        
        self.student_mastery = np.clip(smoothed_mastery, 0, 1)
    
    def _compute_model_likelihood(self, responses: np.ndarray) -> float:
        """Compute model likelihood for convergence checking."""
        likelihood = 0.0
        
        for student_idx in range(self.n_students):
            for item_idx in range(self.n_items):
                if not np.isnan(responses[student_idx, item_idx]):
                    # Predict response probability
                    prob = self._predict_response_probability(student_idx, item_idx)
                    
                    # Add to likelihood
                    if responses[student_idx, item_idx] == 1:
                        likelihood += np.log(max(prob, 1e-10))
                    else:
                        likelihood += np.log(max(1 - prob, 1e-10))
        
        return likelihood
    
    def _predict_response_probability(self, student_idx: int, item_idx: int) -> float:
        """Predict response probability using NCD-enhanced model."""
        # Get relevant concepts for this item
        item_concepts = self.q_matrix[item_idx, :]
        
        # Compute mastery score with NCD weighting
        mastery_scores = self.student_mastery[student_idx, :] * item_concepts
        
        # Apply concept distance weighting
        weighted_score = 0.0
        total_weight = 0.0
        
        for concept_idx in range(self.n_concepts):
            if item_concepts[concept_idx] > 0:
                concept_weight = item_concepts[concept_idx]
                
                # Add influence from related concepts
                for related_idx in range(self.n_concepts):
                    if related_idx != concept_idx:
                        distance = self.concept_distances[concept_idx, related_idx]
                        influence_weight = concept_weight * np.exp(-distance)
                        
                        weighted_score += influence_weight * self.student_mastery[student_idx, related_idx]
                        total_weight += influence_weight
                
                # Add direct concept contribution
                weighted_score += concept_weight * self.student_mastery[student_idx, concept_idx]
                total_weight += concept_weight
        
        if total_weight > 0:
            final_score = weighted_score / total_weight
        else:
            final_score = 0.5
        
        # Apply sigmoid transformation
        return 1.0 / (1.0 + np.exp(-4 * (final_score - 0.5)))
    
    def _compute_cognitive_profiles(self) -> Dict[str, Any]:
        """Compute detailed cognitive profiles for each student."""
        profiles = {}
        
        for student_idx in range(self.n_students):
            student_mastery = self.student_mastery[student_idx, :]
            
            # Compute profile metrics
            profile = {
                'overall_mastery': np.mean(student_mastery),
                'mastery_variance': np.var(student_mastery),
                'strongest_concepts': np.argsort(student_mastery)[-3:].tolist(),
                'weakest_concepts': np.argsort(student_mastery)[:3].tolist(),
                'concept_clusters': self._identify_concept_clusters(student_mastery),
                'learning_trajectory': self._compute_learning_trajectory(student_idx),
                'knowledge_gaps': self._identify_knowledge_gaps(student_mastery)
            }
            
            profiles[f'student_{student_idx}'] = profile
        
        return profiles
    
    def _identify_concept_clusters(self, student_mastery: np.ndarray) -> Dict[str, List[int]]:
        """Identify clusters of concepts with similar mastery levels."""
        # Use concept distances and mastery levels for clustering
        features = np.column_stack([
            self.concept_embeddings.mean(axis=1),  # Concept complexity
            student_mastery  # Student mastery
        ])
        
        # Perform clustering
        n_clusters = min(3, self.n_concepts)
        kmeans = KMeans(n_clusters=n_clusters, random_state=42)
        cluster_labels = kmeans.fit_predict(features)
        
        clusters = {}
        for cluster_id in range(n_clusters):
            cluster_concepts = np.where(cluster_labels == cluster_id)[0].tolist()
            avg_mastery = np.mean(student_mastery[cluster_concepts])
            
            if avg_mastery > 0.7:
                cluster_name = f'strong_cluster_{cluster_id}'
            elif avg_mastery < 0.4:
                cluster_name = f'weak_cluster_{cluster_id}'
            else:
                cluster_name = f'developing_cluster_{cluster_id}'
            
            clusters[cluster_name] = cluster_concepts
        
        return clusters
    
    def _compute_learning_trajectory(self, student_idx: int) -> Dict[str, float]:
        """Compute learning trajectory indicators."""
        student_mastery = self.student_mastery[student_idx, :]
        
        # Compute trajectory metrics
        trajectory = {
            'mastery_trend': np.corrcoef(range(self.n_concepts), student_mastery)[0, 1],
            'consistency': 1.0 - np.std(student_mastery),
            'potential_growth': np.sum(student_mastery < 0.8) / self.n_concepts,
            'mastery_distribution': {
                'low': np.sum(student_mastery < 0.4) / self.n_concepts,
                'medium': np.sum((student_mastery >= 0.4) & (student_mastery < 0.7)) / self.n_concepts,
                'high': np.sum(student_mastery >= 0.7) / self.n_concepts
            }
        }
        
        return trajectory
    
    def _identify_knowledge_gaps(self, student_mastery: np.ndarray) -> List[Dict[str, Any]]:
        """Identify specific knowledge gaps and their relationships."""
        gaps = []
        
        for concept_idx in range(self.n_concepts):
            if student_mastery[concept_idx] < 0.5:  # Below mastery threshold
                # Find related concepts that are mastered
                related_mastered = []
                related_gaps = []
                
                for other_idx in range(self.n_concepts):
                    if other_idx != concept_idx:
                        distance = self.concept_distances[concept_idx, other_idx]
                        
                        if distance < 0.5:  # Close concepts
                            if student_mastery[other_idx] > 0.7:
                                related_mastered.append(other_idx)
                            elif student_mastery[other_idx] < 0.5:
                                related_gaps.append(other_idx)
                
                gap = {
                    'concept_id': concept_idx,
                    'mastery_level': student_mastery[concept_idx],
                    'gap_severity': 0.5 - student_mastery[concept_idx],
                    'related_mastered_concepts': related_mastered,
                    'related_gap_concepts': related_gaps,
                    'intervention_priority': self._compute_intervention_priority(
                        concept_idx, student_mastery
                    )
                }
                
                gaps.append(gap)
        
        # Sort by intervention priority
        gaps.sort(key=lambda x: x['intervention_priority'], reverse=True)
        
        return gaps
    
    def _compute_intervention_priority(self, concept_idx: int, 
                                     student_mastery: np.ndarray) -> float:
        """Compute intervention priority for a concept gap."""
        # Factors: gap severity, concept centrality, prerequisite relationships
        gap_severity = 0.5 - student_mastery[concept_idx]
        
        # Concept centrality (how connected it is to other concepts)
        centrality = np.sum(1.0 / (1.0 + self.concept_distances[concept_idx, :]))
        
        # Prerequisite factor (concepts that depend on this one)
        prerequisite_factor = 0.0
        for other_idx in range(self.n_concepts):
            if other_idx != concept_idx:
                distance = self.concept_distances[concept_idx, other_idx]
                if distance < 0.3 and student_mastery[other_idx] > student_mastery[concept_idx]:
                    prerequisite_factor += 0.1
        
        priority = gap_severity * (1 + 0.1 * centrality + prerequisite_factor)
        
        return priority
    
    def generate_diagnostic_report(self, student_idx: int, concept_names: List[str] = None) -> Dict[str, Any]:
        """
        Generate comprehensive diagnostic report for a student.
        
        Args:
            student_idx: Student index
            concept_names: List of concept names
            
        Returns:
            Detailed diagnostic report
        """
        if concept_names is None:
            concept_names = [f'Concept_{i}' for i in range(self.n_concepts)]
        
        student_mastery = self.student_mastery[student_idx, :]
        profile = self.cognitive_profiles.get(f'student_{student_idx}', {})
        
        report = {
            'student_id': student_idx,
            'overall_assessment': {
                'mastery_level': profile.get('overall_mastery', 0),
                'consistency_score': profile.get('learning_trajectory', {}).get('consistency', 0),
                'growth_potential': profile.get('learning_trajectory', {}).get('potential_growth', 0)
            },
            'concept_mastery': {
                concept_names[i]: {
                    'mastery_score': student_mastery[i],
                    'mastery_level': self._categorize_mastery(student_mastery[i]),
                    'related_concepts': self._get_related_concepts(i, concept_names)
                }
                for i in range(self.n_concepts)
            },
            'knowledge_gaps': profile.get('knowledge_gaps', []),
            'learning_recommendations': self._generate_learning_recommendations(student_idx, concept_names),
            'intervention_priorities': self._get_intervention_priorities(student_idx, concept_names)
        }
        
        return report
    
    def _categorize_mastery(self, mastery_score: float) -> str:
        """Categorize mastery score into levels."""
        if mastery_score >= 0.8:
            return 'Advanced'
        elif mastery_score >= 0.6:
            return 'Proficient'
        elif mastery_score >= 0.4:
            return 'Developing'
        else:
            return 'Beginning'
    
    def _get_related_concepts(self, concept_idx: int, concept_names: List[str]) -> List[Dict[str, Any]]:
        """Get related concepts with their relationships."""
        related = []
        distances = self.concept_distances[concept_idx, :]
        
        # Find closest concepts
        closest_indices = np.argsort(distances)[:4]  # Top 3 closest (excluding self)
        
        for idx in closest_indices:
            if idx != concept_idx:
                related.append({
                    'concept_name': concept_names[idx],
                    'relationship_strength': 1.0 - distances[idx],
                    'distance': distances[idx]
                })
        
        return related
    
    def _generate_learning_recommendations(self, student_idx: int, 
                                         concept_names: List[str]) -> List[Dict[str, Any]]:
        """Generate personalized learning recommendations."""
        recommendations = []
        student_mastery = self.student_mastery[student_idx, :]
        gaps = self.cognitive_profiles.get(f'student_{student_idx}', {}).get('knowledge_gaps', [])
        
        for gap in gaps[:5]:  # Top 5 priority gaps
            concept_idx = gap['concept_id']
            
            recommendation = {
                'concept': concept_names[concept_idx],
                'current_mastery': gap['mastery_level'],
                'target_mastery': 0.7,
                'recommendation_type': self._determine_recommendation_type(gap),
                'suggested_activities': self._suggest_activities(gap),
                'prerequisite_concepts': [
                    concept_names[i] for i in gap.get('related_mastered_concepts', [])
                ],
                'follow_up_concepts': self._get_follow_up_concepts(concept_idx, concept_names)
            }
            
            recommendations.append(recommendation)
        
        return recommendations
    
    def _determine_recommendation_type(self, gap: Dict[str, Any]) -> str:
        """Determine the type of recommendation based on gap analysis."""
        severity = gap['gap_severity']
        
        if severity > 0.3:
            return 'Intensive Intervention'
        elif severity > 0.15:
            return 'Targeted Practice'
        else:
            return 'Reinforcement'
    
    def _suggest_activities(self, gap: Dict[str, Any]) -> List[str]:
        """Suggest specific learning activities."""
        severity = gap['gap_severity']
        
        if severity > 0.3:
            return [
                'Review fundamental concepts',
                'Work through guided examples',
                'Complete prerequisite modules',
                'Schedule one-on-one tutoring'
            ]
        elif severity > 0.15:
            return [
                'Practice similar problems',
                'Review concept explanations',
                'Complete additional exercises',
                'Join study group sessions'
            ]
        else:
            return [
                'Review key concepts',
                'Complete practice problems',
                'Prepare for advanced topics'
            ]
    
    def _get_follow_up_concepts(self, concept_idx: int, concept_names: List[str]) -> List[str]:
        """Get concepts that build upon the current concept."""
        follow_ups = []
        distances = self.concept_distances[concept_idx, :]
        
        # Find concepts that are related but potentially more advanced
        for other_idx in range(self.n_concepts):
            if other_idx != concept_idx and distances[other_idx] < 0.4:
                follow_ups.append(concept_names[other_idx])
        
        return follow_ups[:3]  # Limit to top 3
    
    def _get_intervention_priorities(self, student_idx: int, 
                                   concept_names: List[str]) -> List[Dict[str, Any]]:
        """Get prioritized intervention recommendations."""
        gaps = self.cognitive_profiles.get(f'student_{student_idx}', {}).get('knowledge_gaps', [])
        
        priorities = []
        for gap in gaps[:3]:  # Top 3 priorities
            concept_idx = gap['concept_id']
            
            priority = {
                'concept': concept_names[concept_idx],
                'priority_score': gap['intervention_priority'],
                'urgency_level': self._determine_urgency(gap['intervention_priority']),
                'expected_impact': self._estimate_intervention_impact(gap),
                'time_estimate': self._estimate_intervention_time(gap)
            }
            
            priorities.append(priority)
        
        return priorities
    
    def _determine_urgency(self, priority_score: float) -> str:
        """Determine urgency level based on priority score."""
        if priority_score > 0.7:
            return 'High'
        elif priority_score > 0.4:
            return 'Medium'
        else:
            return 'Low'
    
    def _estimate_intervention_impact(self, gap: Dict[str, Any]) -> str:
        """Estimate the impact of intervention."""
        if len(gap.get('related_gap_concepts', [])) > 2:
            return 'High - Will improve multiple related concepts'
        elif len(gap.get('related_mastered_concepts', [])) > 1:
            return 'Medium - Good foundation exists'
        else:
            return 'Low - May require extensive prerequisite work'
    
    def _estimate_intervention_time(self, gap: Dict[str, Any]) -> str:
        """Estimate time needed for intervention."""
        severity = gap['gap_severity']
        
        if severity > 0.4:
            return '4-6 weeks'
        elif severity > 0.2:
            return '2-3 weeks'
        else:
            return '1-2 weeks'
