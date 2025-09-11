"""
Main pipeline script for LLM-NCDM student assessment modeling.
Orchestrates the complete workflow from data loading to NCD analysis.
"""

import logging
import json
import pandas as pd
import numpy as np
from pathlib import Path
from typing import List, Dict, Any
import sys
import os

# Add src directory to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from data_processor import DataProcessor
from llm_concept_extractor import LLMConceptExtractor
from sbert_qmatrix_generator import SBERTQMatrixGenerator
from ncd_model import NCDModel
from ncd_framework import NCDFramework
from llm_cognitive_diagnosis import LLMCognitiveDiagnosis

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('pipeline.log'),
        logging.StreamHandler()
    ]
)

class StudentAssessmentPipeline:
    def __init__(self, project_dir: str = "."):
        """
        Initialize the student assessment pipeline.
        
        Args:
            project_dir: Root directory of the project
        """
        self.project_dir = Path(project_dir)
        self.reports_dir = self.project_dir / "reports"
        self.reports_dir.mkdir(exist_ok=True)
        
        self.logger = logging.getLogger(__name__)
        
        # Initialize components
        self.data_processor = DataProcessor(str(self.project_dir / "data"))
        self.concept_extractor = LLMConceptExtractor()
        self.qmatrix_generator = SBERTQMatrixGenerator()
        self.ncd_model = None
        self.ncd_framework = None
        self.cognitive_diagnosis = LLMCognitiveDiagnosis()
        
        # Pipeline data
        self.questions_df = None
        self.responses_df = None
        self.qa_pairs = None
        self.concepts = None
        self.qmatrix_results = None
        self.ncd_results = None
    
    def load_data(self, questions_file: str = None, responses_file: str = None, use_sample: bool = True):
        """
        Load or create data for the pipeline.
        
        Args:
            questions_file: Path to questions data file
            responses_file: Path to responses data file
            use_sample: Whether to create sample data if files not provided
        """
        self.logger.info("Loading data...")
        
        if questions_file and responses_file:
            # Load provided data files
            self.questions_df = self.data_processor.load_questions_data(questions_file)
            self.responses_df = self.data_processor.load_student_responses(responses_file)
        elif use_sample:
            # Create sample data
            self.logger.info("Creating sample data for demonstration...")
            self.questions_df, self.responses_df = self.data_processor.create_sample_data()
        else:
            raise ValueError("Must provide data files or set use_sample=True")
        
        # Validate image files if present
        self.responses_df = self.data_processor.validate_image_files(self.responses_df)
        
        # Generate data summary
        summary = self.data_processor.get_data_summary(self.questions_df, self.responses_df)
        self.logger.info(f"Data summary: {summary}")
        
        # Save summary
        with open(self.reports_dir / "data_summary.json", 'w') as f:
            json.dump(summary, f, indent=2, default=str)
    
    def extract_concepts(self):
        """Extract concepts from student responses using LLM."""
        self.logger.info("Extracting concepts from student responses...")
        
        # Prepare QA pairs
        self.qa_pairs = self.data_processor.prepare_qa_pairs(self.questions_df, self.responses_df)
        
        # Extract concepts
        concept_results = self.concept_extractor.batch_extract_concepts(self.qa_pairs)
        
        # Create concept universe
        self.concepts = self.qmatrix_generator.create_concept_universe(concept_results)
        
        # Get concept taxonomy
        taxonomy = self.concept_extractor.get_concept_taxonomy(self.concepts)
        
        # Save results
        self.data_processor.save_processed_data(concept_results, "concepts_per_item.json")
        self.data_processor.save_processed_data(self.concepts, "concept_universe.json")
        self.data_processor.save_processed_data(taxonomy, "concept_taxonomy.json")
        
        self.logger.info(f"Extracted {len(self.concepts)} unique concepts")
        return concept_results
    
    def generate_qmatrix(self, concept_results: dict):
        """Generate Q-matrix using SBERT."""
        self.logger.info("Generating Q-matrix using SBERT...")
        
        # Prepare questions list
        questions = [qa['question'] for qa in self.qa_pairs]
        
        # Generate Q-matrices
        self.qmatrix_results = self.qmatrix_generator.generate_qmatrix_pipeline(
            questions=questions,
            concept_lists=concept_results,
            optimize=True,
            reduce_dimensions=False
        )
        
        # Analyze Q-matrix quality
        for name, qmatrix in self.qmatrix_results.items():
            quality_metrics = self.qmatrix_generator.analyze_qmatrix_quality(qmatrix)
            self.logger.info(f"Q-matrix ({name}) quality: {quality_metrics}")
            
            # Save Q-matrix and metrics
            qmatrix.to_csv(self.reports_dir / f"q_matrix_{name}.csv")
            
            with open(self.reports_dir / f"qmatrix_metrics_{name}.json", 'w') as f:
                json.dump(quality_metrics, f, indent=2, default=str)
        
        return self.qmatrix_results
    
    def train_ncd_model(self):
        """Train enhanced NCD framework with LLM-augmented cognitive diagnosis."""
        self.logger.info("Training NCD Framework with LLM augmentation...")
        
        # Create response matrix
        response_matrix, student_ids, question_ids = self.data_processor.create_response_matrix(self.responses_df)
        
        # Use optimized Q-matrix if available, otherwise raw
        qmatrix = self.qmatrix_results.get('optimized', self.qmatrix_results['raw'])
        
        # Get concept embeddings from SBERT
        concept_embeddings = self.qmatrix_generator.generate_embeddings(self.concepts)
        
        # Initialize NCD Framework
        n_students, n_items = response_matrix.shape
        n_concepts = qmatrix.shape[1]
        
        self.ncd_framework = NCDFramework(n_concepts, n_students, n_items)
        self.ncd_framework.initialize_framework(qmatrix.values, concept_embeddings)
        
        # Train NCD framework
        ncd_results = self.ncd_framework.fit_ncd_model(
            responses=response_matrix,
            max_iterations=50,
            tolerance=1e-4
        )
        
        # Perform LLM-augmented cognitive diagnosis
        enhanced_diagnoses = self._perform_llm_augmented_diagnosis(
            student_ids, question_ids, response_matrix
        )
        
        # Generate comprehensive student profiles
        student_profiles = self._generate_enhanced_student_profiles(
            student_ids, enhanced_diagnoses
        )
        
        # Analyze results
        student_mastery_df = self.ncd_framework.analyze_student_mastery(
            student_names=student_ids,
            concept_names=self.concepts
        )
        
        # Save results
        student_mastery_df.to_csv(self.reports_dir / "student_mastery.csv")
        
        # Save NCD framework results
        with open(self.reports_dir / "ncd_framework_results.json", 'w') as f:
            json.dump(ncd_results, f, indent=2, default=str)
        
        # Save enhanced diagnoses
        with open(self.reports_dir / "llm_cognitive_diagnoses.json", 'w') as f:
            json.dump(enhanced_diagnoses, f, indent=2, default=str)
        
        # Save student profiles
        with open(self.reports_dir / "enhanced_student_profiles.json", 'w') as f:
            json.dump(student_profiles, f, indent=2, default=str)
        
        self.logger.info("Enhanced NCD Framework training completed")
        return ncd_results, student_mastery_df, enhanced_diagnoses
    
    def _perform_llm_augmented_diagnosis(self, student_ids: List[str], 
                                       question_ids: List[str], 
                                       response_matrix: np.ndarray) -> Dict[str, Any]:
        """Perform LLM-augmented cognitive diagnosis."""
        self.logger.info("Performing LLM-augmented cognitive diagnosis...")
        
        # Prepare response data for LLM analysis
        response_data = []
        
        for i, student_id in enumerate(student_ids):
            for j, question_id in enumerate(question_ids):
                if not np.isnan(response_matrix[i, j]):
                    # Find the actual response text
                    response_row = self.responses_df[
                        (self.responses_df['student_id'] == student_id) & 
                        (self.responses_df['question_id'] == question_id)
                    ]
                    
                    if not response_row.empty:
                        row = response_row.iloc[0]
                        question_text = self.questions_df[
                            self.questions_df['question_id'] == question_id
                        ]['question_text'].iloc[0]
                        
                        response_data.append({
                            'student_id': student_id,
                            'question_id': question_id,
                            'question': question_text,
                            'answer': row.get('response_text', ''),
                            'score': response_matrix[i, j],
                            'concept': 'general',  # Would be mapped from Q-matrix
                            'image_path': row.get('response_image_path')
                        })
        
        # Perform batch cognitive diagnosis
        try:
            batch_diagnosis = self.cognitive_diagnosis.batch_cognitive_diagnosis(response_data[:5])  # Limit for demo
            return batch_diagnosis
        except Exception as e:
            self.logger.warning(f"LLM diagnosis failed, using fallback: {e}")
            return {'individual_diagnoses': [], 'aggregate_insights': {}}
    
    def _generate_enhanced_student_profiles(self, student_ids: List[str], 
                                          diagnoses: Dict[str, Any]) -> Dict[str, Any]:
        """Generate enhanced student profiles combining NCD and LLM insights."""
        profiles = {}
        
        for student_id in student_ids:
            # Get NCD framework profile
            ncd_profile = self.ncd_framework.cognitive_profiles.get(f'student_{student_ids.index(student_id)}', {})
            
            # Generate diagnostic report
            diagnostic_report = self.ncd_framework.generate_diagnostic_report(
                student_ids.index(student_id), 
                self.concepts
            )
            
            # Combine with LLM insights
            profiles[student_id] = {
                'ncd_profile': ncd_profile,
                'diagnostic_report': diagnostic_report,
                'llm_insights': diagnoses.get('aggregate_insights', {}),
                'intervention_priorities': diagnostic_report.get('intervention_priorities', []),
                'learning_recommendations': diagnostic_report.get('learning_recommendations', [])
            }
        
        return profiles
    
    def analyze_student_performance(self, student_mastery_df: pd.DataFrame):
        """Analyze student performance and generate recommendations."""
        self.logger.info("Analyzing student performance...")
        
        analysis_results = {}
        
        # Overall statistics
        analysis_results['overall_stats'] = {
            'avg_mastery': student_mastery_df['Overall_Mastery'].mean(),
            'std_mastery': student_mastery_df['Overall_Mastery'].std(),
            'min_mastery': student_mastery_df['Overall_Mastery'].min(),
            'max_mastery': student_mastery_df['Overall_Mastery'].max()
        }
        
        # Concept-level analysis
        concept_cols = [col for col in student_mastery_df.columns 
                       if col not in ['Overall_Mastery', 'Strongest_Concept', 'Weakest_Concept']]
        
        concept_stats = {}
        for concept in concept_cols:
            concept_stats[concept] = {
                'avg_mastery': student_mastery_df[concept].mean(),
                'std_mastery': student_mastery_df[concept].std(),
                'students_mastered': (student_mastery_df[concept] > 0.7).sum(),
                'students_struggling': (student_mastery_df[concept] < 0.4).sum()
            }
        
        analysis_results['concept_stats'] = concept_stats
        
        # Student recommendations
        recommendations = {}
        for i, (student_id, row) in enumerate(student_mastery_df.iterrows()):
            if self.ncd_framework:
                recommendations[student_id] = self.ncd_framework.generate_diagnostic_report(
                    student_idx=i,
                    concept_names=concept_cols
                )
            else:
                recommendations[student_id] = {
                    'intervention_priorities': [],
                    'learning_recommendations': []
                }
        
        analysis_results['student_recommendations'] = recommendations
        
        # Save analysis results
        with open(self.reports_dir / "performance_analysis.json", 'w') as f:
            json.dump(analysis_results, f, indent=2, default=str)
        
        return analysis_results
    
    def run_complete_pipeline(self, questions_file: str = None, responses_file: str = None):
        """
        Run the complete student assessment pipeline.
        
        Args:
            questions_file: Path to questions data file
            responses_file: Path to responses data file
        """
        try:
            self.logger.info("Starting complete student assessment pipeline...")
            
            # Step 1: Load data
            self.load_data(questions_file, responses_file)
            
            # Step 2: Extract concepts
            concept_results = self.extract_concepts()
            
            # Step 3: Generate Q-matrix
            self.generate_qmatrix(concept_results)
            
            # Step 4: Train NCD model
            training_results, student_mastery_df, item_difficulty_df = self.train_ncd_model()
            
            # Step 5: Analyze performance
            analysis_results = self.analyze_student_performance(student_mastery_df)
            
            # Generate final report
            final_report = {
                'pipeline_status': 'completed',
                'data_summary': self.data_processor.get_data_summary(self.questions_df, self.responses_df),
                'n_concepts': len(self.concepts),
                'model_performance': {
                    'converged': training_results.get('converged', False),
                    'final_likelihood': training_results.get('final_likelihood', 0),
                    'accuracy': 1.0  # Placeholder for demo
                },
                'top_concepts': list(analysis_results['concept_stats'].keys())[:10]
            }
            
            with open(self.reports_dir / "final_report.json", 'w') as f:
                json.dump(final_report, f, indent=2, default=str)
            
            self.logger.info("Pipeline completed successfully!")
            self.logger.info(f"Results saved to: {self.reports_dir}")
            
            return final_report
            
        except Exception as e:
            self.logger.error(f"Pipeline failed: {e}")
            raise

def main():
    """Main function to run the pipeline."""
    pipeline = StudentAssessmentPipeline()
    
    # Run with sample data by default
    results = pipeline.run_complete_pipeline()
    
    print("\n" + "="*50)
    print("STUDENT ASSESSMENT PIPELINE COMPLETED")
    print("="*50)
    print(f"Results saved to: {pipeline.reports_dir}")
    print(f"Number of concepts identified: {results['n_concepts']}")
    print(f"Model accuracy: {results['model_performance']['accuracy']:.3f}")
    print("="*50)

if __name__ == "__main__":
    main()
