"""
LLM-Augmented Cognitive Diagnosis Module.
Enhances traditional cognitive diagnosis with LLM insights for improved accuracy.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Any
import logging
import json
import requests
from dataclasses import dataclass
from enum import Enum

class DiagnosisConfidence(Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"

@dataclass
class CognitiveDiagnosis:
    student_id: str
    concept_id: str
    mastery_level: float
    confidence: DiagnosisConfidence
    evidence: List[str]
    llm_reasoning: str
    traditional_score: float
    augmented_score: float

class LLMCognitiveDiagnosis:
    def __init__(self, model_name: str = "llama3.2-vision:11b", 
                 ollama_url: str = "http://localhost:11434"):
        """
        Initialize LLM-augmented cognitive diagnosis system.
        
        Args:
            model_name: LLM model for cognitive analysis
            ollama_url: Ollama server URL
        """
        self.model_name = model_name
        self.ollama_url = ollama_url
        self.logger = logging.getLogger(__name__)
        
        # Diagnosis cache for efficiency
        self.diagnosis_cache = {}
        
        # LLM prompts for different diagnosis tasks
        self.prompts = {
            'concept_mastery': self._get_concept_mastery_prompt(),
            'error_analysis': self._get_error_analysis_prompt(),
            'knowledge_state': self._get_knowledge_state_prompt(),
            'learning_path': self._get_learning_path_prompt()
        }
    
    def _get_concept_mastery_prompt(self) -> str:
        """Get prompt for concept mastery assessment."""
        return """You are an expert educational psychologist specializing in cognitive diagnosis.

Analyze the student's response to determine their mastery level for specific educational concepts.

Consider:
1. Correctness of the answer
2. Problem-solving approach used
3. Mathematical/scientific reasoning demonstrated
4. Common misconceptions or errors
5. Depth of understanding shown

Provide your analysis in JSON format:
{
    "mastery_level": 0.0-1.0,
    "confidence": "low|medium|high",
    "evidence": ["evidence1", "evidence2", ...],
    "reasoning": "detailed explanation of your assessment",
    "misconceptions": ["misconception1", ...],
    "strengths": ["strength1", "strength2", ...]
}"""

    def _get_error_analysis_prompt(self) -> str:
        """Get prompt for error pattern analysis."""
        return """You are an expert in educational error analysis and misconception identification.

Analyze the student's incorrect or partially correct response to identify:
1. Specific errors made
2. Underlying misconceptions
3. Cognitive gaps
4. Procedural vs conceptual errors

Provide detailed error analysis in JSON format:
{
    "error_type": "procedural|conceptual|careless|systematic",
    "specific_errors": ["error1", "error2", ...],
    "misconceptions": ["misconception1", ...],
    "cognitive_gaps": ["gap1", "gap2", ...],
    "severity": "low|medium|high",
    "intervention_suggestions": ["suggestion1", ...]
}"""

    def _get_knowledge_state_prompt(self) -> str:
        """Get prompt for knowledge state assessment."""
        return """You are an expert cognitive scientist analyzing student knowledge states.

Based on the student's responses across multiple questions, assess their overall knowledge state for given concepts.

Consider:
1. Consistency across responses
2. Transfer of knowledge between problems
3. Depth vs breadth of understanding
4. Prerequisite knowledge gaps
5. Advanced understanding indicators

Provide knowledge state assessment in JSON format:
{
    "overall_mastery": 0.0-1.0,
    "consistency_score": 0.0-1.0,
    "knowledge_depth": "surface|developing|deep",
    "transfer_ability": "low|medium|high",
    "prerequisite_gaps": ["gap1", "gap2", ...],
    "advanced_indicators": ["indicator1", ...],
    "learning_trajectory": "declining|stable|improving"
}"""

    def _get_learning_path_prompt(self) -> str:
        """Get prompt for learning path recommendations."""
        return """You are an expert educational advisor specializing in personalized learning paths.

Based on the student's current knowledge state and performance patterns, recommend an optimal learning path.

Consider:
1. Current strengths and weaknesses
2. Prerequisite relationships between concepts
3. Learning style indicators
4. Motivation and engagement factors
5. Optimal sequencing of topics

Provide learning path recommendations in JSON format:
{
    "immediate_priorities": ["concept1", "concept2", ...],
    "prerequisite_work": ["prereq1", "prereq2", ...],
    "learning_sequence": ["step1", "step2", ...],
    "estimated_timeline": "timeline description",
    "learning_strategies": ["strategy1", "strategy2", ...],
    "assessment_checkpoints": ["checkpoint1", ...]
}"""

    def _call_llm_for_diagnosis(self, prompt: str, context: str, 
                               image_path: str = None) -> Dict[str, Any]:
        """Call LLM for cognitive diagnosis analysis."""
        try:
            payload = {
                "model": self.model_name,
                "prompt": f"{prompt}\n\nContext: {context}",
                "stream": False,
                "options": {
                    "temperature": 0.1,  # Low temperature for consistent analysis
                    "top_p": 0.9
                }
            }
            
            # Add image if provided and model supports vision
            if image_path and "vision" in self.model_name.lower():
                import base64
                with open(image_path, "rb") as img_file:
                    img_data = base64.b64encode(img_file.read()).decode('utf-8')
                payload["images"] = [img_data]
            
            response = requests.post(
                f"{self.ollama_url}/api/generate",
                json=payload,
                timeout=120
            )
            
            if response.status_code == 200:
                result = response.json().get("response", "")
                try:
                    return json.loads(result)
                except json.JSONDecodeError:
                    # Try to extract JSON from response
                    return self._extract_json_from_text(result)
            
        except Exception as e:
            self.logger.error(f"LLM diagnosis call failed: {e}")
        
        return {}
    
    def _extract_json_from_text(self, text: str) -> Dict[str, Any]:
        """Extract JSON from LLM response text."""
        try:
            # Find JSON-like content between braces
            start = text.find('{')
            end = text.rfind('}') + 1
            
            if start != -1 and end > start:
                json_str = text[start:end]
                return json.loads(json_str)
        except:
            pass
        
        return {}
    
    def diagnose_concept_mastery(self, student_id: str, concept_name: str,
                                question: str, answer: str, 
                                traditional_score: float,
                                image_path: str = None) -> CognitiveDiagnosis:
        """
        Perform LLM-augmented concept mastery diagnosis.
        
        Args:
            student_id: Student identifier
            concept_name: Concept being assessed
            question: The question asked
            answer: Student's answer
            traditional_score: Traditional scoring result
            image_path: Path to image response (if any)
            
        Returns:
            Comprehensive cognitive diagnosis
        """
        # Create context for LLM analysis
        context = f"""
        Student ID: {student_id}
        Concept: {concept_name}
        Question: {question}
        Student Answer: {answer}
        Traditional Score: {traditional_score}
        """
        
        # Get LLM analysis
        llm_result = self._call_llm_for_diagnosis(
            self.prompts['concept_mastery'], 
            context, 
            image_path
        )
        
        # Extract diagnosis components
        mastery_level = llm_result.get('mastery_level', traditional_score)
        confidence_str = llm_result.get('confidence', 'medium')
        confidence = DiagnosisConfidence(confidence_str)
        evidence = llm_result.get('evidence', [])
        reasoning = llm_result.get('reasoning', 'Analysis not available')
        
        # Compute augmented score (blend traditional and LLM scores)
        augmented_score = self._compute_augmented_score(
            traditional_score, mastery_level, confidence
        )
        
        diagnosis = CognitiveDiagnosis(
            student_id=student_id,
            concept_id=concept_name,
            mastery_level=mastery_level,
            confidence=confidence,
            evidence=evidence,
            llm_reasoning=reasoning,
            traditional_score=traditional_score,
            augmented_score=augmented_score
        )
        
        # Cache diagnosis
        cache_key = f"{student_id}_{concept_name}"
        self.diagnosis_cache[cache_key] = diagnosis
        
        return diagnosis
    
    def _compute_augmented_score(self, traditional_score: float, 
                                llm_score: float, 
                                confidence: DiagnosisConfidence) -> float:
        """Compute augmented score blending traditional and LLM assessments."""
        # Weight based on confidence
        confidence_weights = {
            DiagnosisConfidence.LOW: 0.2,
            DiagnosisConfidence.MEDIUM: 0.5,
            DiagnosisConfidence.HIGH: 0.8
        }
        
        llm_weight = confidence_weights[confidence]
        traditional_weight = 1.0 - llm_weight
        
        augmented = traditional_weight * traditional_score + llm_weight * llm_score
        
        return np.clip(augmented, 0.0, 1.0)
    
    def batch_cognitive_diagnosis(self, student_responses: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Perform batch cognitive diagnosis for multiple students/responses.
        
        Args:
            student_responses: List of response dictionaries
            
        Returns:
            Batch diagnosis results
        """
        batch_results = {
            'individual_diagnoses': [],
            'aggregate_insights': {},
            'intervention_priorities': []
        }
        
        for response in student_responses:
            diagnosis = self.diagnose_concept_mastery(
                student_id=response['student_id'],
                concept_name=response['concept'],
                question=response['question'],
                answer=response['answer'],
                traditional_score=response.get('score', 0.5),
                image_path=response.get('image_path')
            )
            
            batch_results['individual_diagnoses'].append(diagnosis)
        
        # Generate aggregate insights
        batch_results['aggregate_insights'] = self._generate_aggregate_insights(
            batch_results['individual_diagnoses']
        )
        
        return batch_results
    
    def _generate_aggregate_insights(self, diagnoses: List[CognitiveDiagnosis]) -> Dict[str, Any]:
        """Generate aggregate insights from batch diagnoses."""
        if not diagnoses:
            return {}
        
        # Aggregate statistics
        traditional_scores = [d.traditional_score for d in diagnoses]
        augmented_scores = [d.augmented_score for d in diagnoses]
        
        insights = {
            'total_diagnoses': len(diagnoses),
            'average_traditional_score': np.mean(traditional_scores),
            'average_augmented_score': np.mean(augmented_scores),
            'score_improvement': np.mean(augmented_scores) - np.mean(traditional_scores),
            'confidence_distribution': self._analyze_confidence_distribution(diagnoses),
            'common_misconceptions': self._identify_common_misconceptions(diagnoses),
            'intervention_recommendations': self._generate_batch_interventions(diagnoses)
        }
        
        return insights
    
    def _analyze_confidence_distribution(self, diagnoses: List[CognitiveDiagnosis]) -> Dict[str, int]:
        """Analyze distribution of diagnosis confidence levels."""
        confidence_counts = {
            'low': 0,
            'medium': 0,
            'high': 0
        }
        
        for diagnosis in diagnoses:
            confidence_counts[diagnosis.confidence.value] += 1
        
        return confidence_counts
    
    def _identify_common_misconceptions(self, diagnoses: List[CognitiveDiagnosis]) -> List[str]:
        """Identify common misconceptions across diagnoses."""
        # This would require storing misconception data in the diagnosis
        # For now, return placeholder
        return ["Common misconception analysis requires extended diagnosis data"]
    
    def _generate_batch_interventions(self, diagnoses: List[CognitiveDiagnosis]) -> List[Dict[str, Any]]:
        """Generate intervention recommendations for batch of students."""
        interventions = []
        
        # Group by concept
        concept_groups = {}
        for diagnosis in diagnoses:
            concept = diagnosis.concept_id
            if concept not in concept_groups:
                concept_groups[concept] = []
            concept_groups[concept].append(diagnosis)
        
        # Generate interventions per concept
        for concept, concept_diagnoses in concept_groups.items():
            low_performers = [d for d in concept_diagnoses if d.augmented_score < 0.5]
            
            if low_performers:
                interventions.append({
                    'concept': concept,
                    'students_needing_help': len(low_performers),
                    'average_score': np.mean([d.augmented_score for d in low_performers]),
                    'intervention_type': 'group_remediation' if len(low_performers) > 3 else 'individual_support',
                    'priority': 'high' if len(low_performers) > len(concept_diagnoses) * 0.5 else 'medium'
                })
        
        return sorted(interventions, key=lambda x: x['students_needing_help'], reverse=True)
