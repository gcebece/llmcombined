"""
Non-negative Concept Discovery (NCD) model for student knowledge assessment.
Implements NCDM algorithm to identify student strengths and weaknesses.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
import logging
from scipy.optimize import minimize
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

class NCDModel:
    def __init__(self, n_concepts: int, n_students: int, n_items: int):
        """
        Initialize NCD Model.
        
        Args:
            n_concepts: Number of concepts
            n_students: Number of students
            n_items: Number of items/questions
        """
        self.n_concepts = n_concepts
        self.n_students = n_students
        self.n_items = n_items
        self.logger = logging.getLogger(__name__)
        
        # Model parameters
        self.student_mastery = None  # Shape: (n_students, n_concepts)
        self.item_difficulty = None  # Shape: (n_items,)
        self.q_matrix = None         # Shape: (n_items, n_concepts)
        
        # Training history
        self.training_history = []
        
    def initialize_parameters(self, q_matrix: np.ndarray, random_seed: int = 42):
        """
        Initialize model parameters.
        
        Args:
            q_matrix: Q-matrix defining item-concept relationships
            random_seed: Random seed for reproducibility
        """
        np.random.seed(random_seed)
        
        self.q_matrix = q_matrix
        
        # Initialize student mastery (0-1 range)
        self.student_mastery = np.random.uniform(0.1, 0.9, (self.n_students, self.n_concepts))
        
        # Initialize item difficulty (-3 to 3 range)
        self.item_difficulty = np.random.normal(0, 1, self.n_items)
        
        self.logger.info("Initialized NCD model parameters")
    
    def predict_response_probability(self, student_idx: int, item_idx: int) -> float:
        """
        Predict probability of correct response for a student-item pair.
        
        Args:
            student_idx: Student index
            item_idx: Item index
            
        Returns:
            Probability of correct response
        """
        # Get relevant concepts for this item
        item_concepts = self.q_matrix[item_idx, :]
        
        # Calculate mastery score for this item
        mastery_score = np.dot(self.student_mastery[student_idx, :], item_concepts)
        
        # Apply sigmoid function with item difficulty
        logit = mastery_score - self.item_difficulty[item_idx]
        probability = 1 / (1 + np.exp(-logit))
        
        return probability
    
    def predict_all_responses(self) -> np.ndarray:
        """
        Predict response probabilities for all student-item pairs.
        
        Returns:
            Matrix of response probabilities (n_students, n_items)
        """
        probabilities = np.zeros((self.n_students, self.n_items))
        
        for s in range(self.n_students):
            for i in range(self.n_items):
                probabilities[s, i] = self.predict_response_probability(s, i)
        
        return probabilities
    
    def compute_likelihood(self, responses: np.ndarray) -> float:
        """
        Compute log-likelihood of observed responses.
        
        Args:
            responses: Observed response matrix (n_students, n_items)
            
        Returns:
            Log-likelihood value
        """
        probabilities = self.predict_all_responses()
        
        # Avoid log(0) by clipping probabilities
        probabilities = np.clip(probabilities, 1e-10, 1 - 1e-10)
        
        # Calculate log-likelihood
        log_likelihood = 0
        for s in range(self.n_students):
            for i in range(self.n_items):
                if not np.isnan(responses[s, i]):  # Handle missing responses
                    if responses[s, i] == 1:
                        log_likelihood += np.log(probabilities[s, i])
                    else:
                        log_likelihood += np.log(1 - probabilities[s, i])
        
        return log_likelihood
    
    def em_step(self, responses: np.ndarray, learning_rate: float = 0.01) -> float:
        """
        Perform one EM step for parameter estimation.
        
        Args:
            responses: Observed response matrix
            learning_rate: Learning rate for gradient updates
            
        Returns:
            Current log-likelihood
        """
        # E-step: Calculate expected sufficient statistics
        probabilities = self.predict_all_responses()
        
        # M-step: Update parameters using gradient ascent
        
        # Update student mastery
        for s in range(self.n_students):
            for c in range(self.n_concepts):
                gradient = 0
                for i in range(self.n_items):
                    if not np.isnan(responses[s, i]) and self.q_matrix[i, c] > 0:
                        prob = probabilities[s, i]
                        error = responses[s, i] - prob
                        gradient += error * self.q_matrix[i, c]
                
                # Update with non-negativity constraint
                self.student_mastery[s, c] = max(0, 
                    self.student_mastery[s, c] + learning_rate * gradient)
        
        # Update item difficulty
        for i in range(self.n_items):
            gradient = 0
            for s in range(self.n_students):
                if not np.isnan(responses[s, i]):
                    prob = probabilities[s, i]
                    error = responses[s, i] - prob
                    gradient -= error  # Negative because difficulty decreases probability
            
            self.item_difficulty[i] += learning_rate * gradient
        
        # Normalize student mastery to [0, 1]
        self.student_mastery = np.clip(self.student_mastery, 0, 1)
        
        return self.compute_likelihood(responses)
    
    def fit(self, responses: np.ndarray, max_iterations: int = 100, 
            tolerance: float = 1e-4, learning_rate: float = 0.01) -> Dict:
        """
        Fit the NCD model to response data.
        
        Args:
            responses: Response matrix (n_students, n_items)
            max_iterations: Maximum number of iterations
            tolerance: Convergence tolerance
            learning_rate: Learning rate for parameter updates
            
        Returns:
            Training metrics and history
        """
        self.training_history = []
        prev_likelihood = float('-inf')
        
        for iteration in range(max_iterations):
            likelihood = self.em_step(responses, learning_rate)
            
            # Record training metrics
            metrics = {
                'iteration': iteration,
                'log_likelihood': likelihood,
                'improvement': likelihood - prev_likelihood
            }
            self.training_history.append(metrics)
            
            # Check convergence
            if abs(likelihood - prev_likelihood) < tolerance:
                self.logger.info(f"Converged after {iteration + 1} iterations")
                break
            
            prev_likelihood = likelihood
            
            if iteration % 10 == 0:
                self.logger.info(f"Iteration {iteration}: Log-likelihood = {likelihood:.4f}")
        
        # Calculate final metrics
        final_metrics = self.evaluate_model(responses)
        
        return {
            'training_history': self.training_history,
            'final_metrics': final_metrics,
            'converged': abs(likelihood - prev_likelihood) < tolerance
        }
    
    def evaluate_model(self, responses: np.ndarray) -> Dict:
        """
        Evaluate model performance on response data.
        
        Args:
            responses: True response matrix
            
        Returns:
            Dictionary of evaluation metrics
        """
        probabilities = self.predict_all_responses()
        predictions = (probabilities > 0.5).astype(int)
        
        # Calculate metrics only for non-missing responses
        mask = ~np.isnan(responses)
        true_responses = responses[mask]
        pred_responses = predictions[mask]
        
        accuracy = accuracy_score(true_responses, pred_responses)
        precision, recall, f1, _ = precision_recall_fscore_support(
            true_responses, pred_responses, average='binary'
        )
        
        # Calculate AUC-like metric
        prob_responses = probabilities[mask]
        
        return {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'log_likelihood': self.compute_likelihood(responses),
            'n_parameters': self.n_students * self.n_concepts + self.n_items
        }
    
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
    
    def analyze_item_difficulty(self, item_names: List[str] = None) -> pd.DataFrame:
        """
        Analyze item difficulty parameters.
        
        Args:
            item_names: List of item names
            
        Returns:
            DataFrame with item difficulty analysis
        """
        if item_names is None:
            item_names = [f"Item_{i}" for i in range(self.n_items)]
        
        difficulty_df = pd.DataFrame({
            'Item': item_names,
            'Difficulty': self.item_difficulty,
            'Difficulty_Level': pd.cut(self.item_difficulty, 
                                     bins=[-np.inf, -1, 0, 1, np.inf],
                                     labels=['Easy', 'Medium-Easy', 'Medium-Hard', 'Hard'])
        })
        
        return difficulty_df.sort_values('Difficulty')
    
    def identify_learning_gaps(self, mastery_threshold: float = 0.6) -> Dict[str, List[str]]:
        """
        Identify learning gaps for each student.
        
        Args:
            mastery_threshold: Threshold below which concept is considered not mastered
            
        Returns:
            Dictionary mapping student indices to lists of weak concepts
        """
        learning_gaps = {}
        
        for s in range(self.n_students):
            weak_concepts = []
            for c in range(self.n_concepts):
                if self.student_mastery[s, c] < mastery_threshold:
                    weak_concepts.append(c)
            learning_gaps[f"Student_{s}"] = weak_concepts
        
        return learning_gaps
    
    def recommend_interventions(self, student_idx: int, concept_names: List[str] = None) -> Dict:
        """
        Recommend learning interventions for a specific student.
        
        Args:
            student_idx: Index of the student
            concept_names: List of concept names
            
        Returns:
            Dictionary with intervention recommendations
        """
        if concept_names is None:
            concept_names = [f"Concept_{i}" for i in range(self.n_concepts)]
        
        student_mastery = self.student_mastery[student_idx, :]
        
        # Sort concepts by mastery level
        concept_mastery = list(zip(concept_names, student_mastery))
        concept_mastery.sort(key=lambda x: x[1])
        
        recommendations = {
            'student_id': student_idx,
            'overall_mastery': np.mean(student_mastery),
            'weakest_concepts': [name for name, mastery in concept_mastery[:3]],
            'strongest_concepts': [name for name, mastery in concept_mastery[-3:]],
            'priority_interventions': [],
            'reinforcement_opportunities': []
        }
        
        # Priority interventions (mastery < 0.4)
        for name, mastery in concept_mastery:
            if mastery < 0.4:
                recommendations['priority_interventions'].append({
                    'concept': name,
                    'mastery_level': mastery,
                    'urgency': 'High'
                })
        
        # Reinforcement opportunities (0.6 < mastery < 0.8)
        for name, mastery in concept_mastery:
            if 0.6 < mastery < 0.8:
                recommendations['reinforcement_opportunities'].append({
                    'concept': name,
                    'mastery_level': mastery,
                    'potential': 'Medium'
                })
        
        return recommendations
