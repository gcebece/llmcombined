"""
Data processing pipeline for student assessment data.
Handles both text and image inputs, data validation, and preprocessing.
"""

import pandas as pd
import numpy as np
import json
import os
from typing import Dict, List, Any, Tuple, Optional, Union
from PIL import Image
import logging
from pathlib import Path

class DataProcessor:
    def __init__(self, data_dir: str = "data"):
        """
        Initialize data processor.
        
        Args:
            data_dir: Directory for storing processed data
        """
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(exist_ok=True)
        self.logger = logging.getLogger(__name__)
        
        # Create subdirectories
        (self.data_dir / "raw").mkdir(exist_ok=True)
        (self.data_dir / "processed").mkdir(exist_ok=True)
        (self.data_dir / "images").mkdir(exist_ok=True)
    
    def load_questions_data(self, file_path: str) -> pd.DataFrame:
        """
        Load questions data from CSV or JSON file.
        
        Expected format:
        - CSV: columns [question_id, question_text, subject, difficulty_level]
        - JSON: list of dictionaries with same keys
        
        Args:
            file_path: Path to questions data file
            
        Returns:
            DataFrame with questions data
        """
        try:
            if file_path.endswith('.csv'):
                df = pd.read_csv(file_path)
            elif file_path.endswith('.json'):
                with open(file_path, 'r') as f:
                    data = json.load(f)
                df = pd.DataFrame(data)
            else:
                raise ValueError("Unsupported file format. Use CSV or JSON.")
            
            # Validate required columns
            required_cols = ['question_id', 'question_text']
            missing_cols = [col for col in required_cols if col not in df.columns]
            if missing_cols:
                raise ValueError(f"Missing required columns: {missing_cols}")
            
            self.logger.info(f"Loaded {len(df)} questions from {file_path}")
            return df
            
        except Exception as e:
            self.logger.error(f"Error loading questions data: {e}")
            raise
    
    def load_student_responses(self, file_path: str) -> pd.DataFrame:
        """
        Load student responses data.
        
        Expected format:
        - CSV: columns [student_id, question_id, response_text, response_image_path, score]
        - JSON: list of dictionaries with same keys
        
        Args:
            file_path: Path to responses data file
            
        Returns:
            DataFrame with student responses
        """
        try:
            if file_path.endswith('.csv'):
                df = pd.read_csv(file_path)
            elif file_path.endswith('.json'):
                with open(file_path, 'r') as f:
                    data = json.load(f)
                df = pd.DataFrame(data)
            else:
                raise ValueError("Unsupported file format. Use CSV or JSON.")
            
            # Validate required columns
            required_cols = ['student_id', 'question_id']
            missing_cols = [col for col in required_cols if col not in df.columns]
            if missing_cols:
                raise ValueError(f"Missing required columns: {missing_cols}")
            
            # Ensure at least one response type exists
            if 'response_text' not in df.columns and 'response_image_path' not in df.columns:
                raise ValueError("Must have either 'response_text' or 'response_image_path' column")
            
            self.logger.info(f"Loaded {len(df)} student responses from {file_path}")
            return df
            
        except Exception as e:
            self.logger.error(f"Error loading student responses: {e}")
            raise
    
    def create_sample_data(self):
        """Create sample questions and responses for demonstration."""
        
        # Sample questions with varied difficulty and concepts
        questions_data = [
            {
                'question_id': 'Q001',
                'question_text': 'Calculate the derivative of f(x) = 3x^2 + 2x - 1',
                'subject': 'Mathematics',
                'difficulty': 'Medium',
                'concepts': ['calculus', 'derivatives', 'polynomial functions']
            },
            {
                'question_id': 'Q002', 
                'question_text': 'A ball is thrown upward with initial velocity 20 m/s. Find the maximum height.',
                'subject': 'Physics',
                'difficulty': 'Medium',
                'concepts': ['kinematics', 'projectile motion', 'physics equations']
            },
            {
                'question_id': 'Q003',
                'question_text': 'Solve the equation: 2x + 5 = 13',
                'subject': 'Mathematics', 
                'difficulty': 'Easy',
                'concepts': ['algebra', 'linear equations', 'solving equations']
            },
            {
                'question_id': 'Q004',
                'question_text': 'Find the area under the curve y = x^2 from x=0 to x=2',
                'subject': 'Mathematics',
                'difficulty': 'Hard',
                'concepts': ['calculus', 'integration', 'area calculation']
            },
            {
                'question_id': 'Q005',
                'question_text': 'Calculate the force required to accelerate a 5kg mass at 2 m/s^2',
                'subject': 'Physics',
                'difficulty': 'Easy',
                'concepts': ['force', 'acceleration', 'Newton\'s laws']
            },
            {
                'question_id': 'Q006',
                'question_text': 'Integrate ∫(2x + 3)dx from 0 to 5',
                'subject': 'Mathematics',
                'difficulty': 'Medium',
                'concepts': ['calculus', 'integration', 'definite integrals']
            },
            {
                'question_id': 'Q007',
                'question_text': 'Find the velocity of an object after 3 seconds if it starts from rest with acceleration 4 m/s²',
                'subject': 'Physics',
                'difficulty': 'Easy',
                'concepts': ['kinematics', 'velocity', 'acceleration']
            },
            {
                'question_id': 'Q008',
                'question_text': 'Solve the quadratic equation: x² - 5x + 6 = 0',
                'subject': 'Mathematics',
                'difficulty': 'Medium',
                'concepts': ['algebra', 'quadratic equations', 'factoring']
            }
        ]
        
        # Sample student responses with varied performance patterns
        responses_data = [
            # Student S001 - Strong in calculus, weak in physics
            {'student_id': 'S001', 'question_id': 'Q001', 'response_text': 'f\'(x) = 6x + 2', 'score': 1},
            {'student_id': 'S001', 'question_id': 'Q002', 'response_text': 'I think it goes up and comes down', 'score': 0},
            {'student_id': 'S001', 'question_id': 'Q003', 'response_text': '2x = 8, so x = 4', 'score': 1},
            {'student_id': 'S001', 'question_id': 'Q004', 'response_text': '∫x²dx = x³/3, from 0 to 2 = 8/3', 'score': 1},
            {'student_id': 'S001', 'question_id': 'Q005', 'response_text': 'F = ma, so F = 5 × 2 = 10N', 'score': 1},
            {'student_id': 'S001', 'question_id': 'Q006', 'response_text': '∫(2x+3)dx = x² + 3x, [0,5] = 25 + 15 = 40', 'score': 1},
            {'student_id': 'S001', 'question_id': 'Q007', 'response_text': 'v = u + at, not sure about the numbers', 'score': 0},
            {'student_id': 'S001', 'question_id': 'Q008', 'response_text': '(x-2)(x-3) = 0, so x = 2 or x = 3', 'score': 1},
            
            # Student S002 - Average performance across all areas
            {'student_id': 'S002', 'question_id': 'Q001', 'response_text': 'f\'(x) = 6x + 2', 'score': 1},
            {'student_id': 'S002', 'question_id': 'Q002', 'response_text': 'h = v²/2g = 400/20 = 20m', 'score': 1},
            {'student_id': 'S002', 'question_id': 'Q003', 'response_text': '2x = 8, x = 4', 'score': 1},
            {'student_id': 'S002', 'question_id': 'Q004', 'response_text': 'Area = ∫x²dx, but I forgot the formula', 'score': 0},
            {'student_id': 'S002', 'question_id': 'Q005', 'response_text': 'F = ma = 5 × 2 = 10N', 'score': 1},
            {'student_id': 'S002', 'question_id': 'Q006', 'response_text': 'Integration gives x² + 3x', 'score': 0},
            {'student_id': 'S002', 'question_id': 'Q007', 'response_text': 'v = 0 + 4×3 = 12 m/s', 'score': 1},
            {'student_id': 'S002', 'question_id': 'Q008', 'response_text': 'x² - 5x + 6 = (x-2)(x-3)', 'score': 1},
            
            # Student S003 - Weak in math, strong in physics
            {'student_id': 'S003', 'question_id': 'Q001', 'response_text': 'Derivative means slope, so maybe 6x?', 'score': 0},
            {'student_id': 'S003', 'question_id': 'Q002', 'response_text': 'Using v² = u² + 2as, at max height v=0, so h = u²/2g = 400/20 = 20m', 'score': 1},
            {'student_id': 'S003', 'question_id': 'Q003', 'response_text': '2x + 5 = 13, so 2x = 8, x = 4', 'score': 1},
            {'student_id': 'S003', 'question_id': 'Q004', 'response_text': 'I don\'t know integration well', 'score': 0},
            {'student_id': 'S003', 'question_id': 'Q005', 'response_text': 'Newton\'s second law: F = ma = 5kg × 2m/s² = 10N', 'score': 1},
            {'student_id': 'S003', 'question_id': 'Q006', 'response_text': 'Integration is hard for me', 'score': 0},
            {'student_id': 'S003', 'question_id': 'Q007', 'response_text': 'v = u + at = 0 + 4×3 = 12 m/s', 'score': 1},
            {'student_id': 'S003', 'question_id': 'Q008', 'response_text': 'Quadratic equations are confusing', 'score': 0},
            
            # Student S004 - High performer
            {'student_id': 'S004', 'question_id': 'Q001', 'response_text': 'f\'(x) = d/dx(3x² + 2x - 1) = 6x + 2', 'score': 1},
            {'student_id': 'S004', 'question_id': 'Q002', 'response_text': 'At maximum height, v = 0. Using v² = u² - 2gh: 0 = 400 - 20h, h = 20m', 'score': 1},
            {'student_id': 'S004', 'question_id': 'Q003', 'response_text': '2x + 5 = 13 → 2x = 8 → x = 4', 'score': 1},
            {'student_id': 'S004', 'question_id': 'Q004', 'response_text': '∫₀² x² dx = [x³/3]₀² = 8/3 - 0 = 8/3', 'score': 1},
            {'student_id': 'S004', 'question_id': 'Q005', 'response_text': 'F = ma = 5 kg × 2 m/s² = 10 N', 'score': 1},
            {'student_id': 'S004', 'question_id': 'Q006', 'response_text': '∫₀⁵ (2x + 3)dx = [x² + 3x]₀⁵ = 25 + 15 = 40', 'score': 1},
            {'student_id': 'S004', 'question_id': 'Q007', 'response_text': 'v = u + at = 0 + 4(3) = 12 m/s', 'score': 1},
            {'student_id': 'S004', 'question_id': 'Q008', 'response_text': 'x² - 5x + 6 = (x-2)(x-3) = 0, so x = 2 or x = 3', 'score': 1},
            
            # Student S005 - Struggling student
            {'student_id': 'S005', 'question_id': 'Q001', 'response_text': 'I don\'t understand derivatives', 'score': 0},
            {'student_id': 'S005', 'question_id': 'Q002', 'response_text': 'The ball goes up then down', 'score': 0},
            {'student_id': 'S005', 'question_id': 'Q003', 'response_text': 'x = 4', 'score': 1},
            {'student_id': 'S005', 'question_id': 'Q004', 'response_text': 'Area under curve is hard', 'score': 0},
            {'student_id': 'S005', 'question_id': 'Q005', 'response_text': 'Force = 10 something', 'score': 0},
            {'student_id': 'S005', 'question_id': 'Q006', 'response_text': 'Integration is too difficult', 'score': 0},
            {'student_id': 'S005', 'question_id': 'Q007', 'response_text': 'Velocity increases with time', 'score': 0},
            {'student_id': 'S005', 'question_id': 'Q008', 'response_text': 'I can\'t solve quadratic equations', 'score': 0}
        ]
        
        questions_df = pd.DataFrame(questions_data)
        responses_df = pd.DataFrame(responses_data)
        
        # Save sample data
        questions_df.to_csv(self.data_dir / "raw" / "sample_questions.csv", index=False)
        responses_df.to_csv(self.data_dir / "raw" / "sample_responses.csv", index=False)
        
        self.logger.info("Created sample data files")
        return questions_df, responses_df
    
    def validate_image_files(self, responses_df: pd.DataFrame) -> pd.DataFrame:
        """
        Validate that image files exist and are readable.
        
        Args:
            responses_df: DataFrame with response data
            
        Returns:
            DataFrame with validated image paths
        """
        if 'response_image_path' not in responses_df.columns:
            return responses_df
        
        validated_df = responses_df.copy()
        
        for idx, row in responses_df.iterrows():
            if pd.notna(row.get('response_image_path')):
                image_path = row['response_image_path']
                
                if not os.path.exists(image_path):
                    self.logger.warning(f"Image file not found: {image_path}")
                    validated_df.at[idx, 'response_image_path'] = None
                    continue
                
                try:
                    # Try to open image to validate format
                    with Image.open(image_path) as img:
                        img.verify()
                except Exception as e:
                    self.logger.warning(f"Invalid image file {image_path}: {e}")
                    validated_df.at[idx, 'response_image_path'] = None
        
        return validated_df
    
    def create_response_matrix(self, responses_df: pd.DataFrame) -> Tuple[np.ndarray, List[str], List[str]]:
        """
        Create response matrix for NCD model training.
        
        Args:
            responses_df: DataFrame with student responses
            
        Returns:
            Tuple of (response_matrix, student_ids, question_ids)
        """
        # Get unique students and questions
        student_ids = sorted(responses_df['student_id'].unique())
        question_ids = sorted(responses_df['question_id'].unique())
        
        # Create response matrix
        n_students = len(student_ids)
        n_questions = len(question_ids)
        response_matrix = np.full((n_students, n_questions), np.nan)
        
        # Fill matrix with scores
        for _, row in responses_df.iterrows():
            student_idx = student_ids.index(row['student_id'])
            question_idx = question_ids.index(row['question_id'])
            
            if 'score' in row and pd.notna(row['score']):
                response_matrix[student_idx, question_idx] = row['score']
        
        self.logger.info(f"Created response matrix: {n_students} students × {n_questions} questions")
        return response_matrix, student_ids, question_ids
    
    def prepare_qa_pairs(self, questions_df: pd.DataFrame, responses_df: pd.DataFrame) -> List[Dict[str, Any]]:
        """
        Prepare question-answer pairs for concept extraction.
        
        Args:
            questions_df: DataFrame with questions
            responses_df: DataFrame with responses
            
        Returns:
            List of QA pair dictionaries
        """
        qa_pairs = []
        
        # Create question lookup
        question_lookup = questions_df.set_index('question_id')['question_text'].to_dict()
        
        for _, response in responses_df.iterrows():
            question_id = response['question_id']
            
            if question_id not in question_lookup:
                self.logger.warning(f"Question {question_id} not found in questions data")
                continue
            
            qa_pair = {
                'id': f"{response['student_id']}_{question_id}",
                'question_id': question_id,
                'student_id': response['student_id'],
                'question': question_lookup[question_id]
            }
            
            # Add text response if available
            if 'response_text' in response and pd.notna(response['response_text']):
                qa_pair['answer'] = response['response_text']
            
            # Add image path if available
            if 'response_image_path' in response and pd.notna(response['response_image_path']):
                qa_pair['image_path'] = response['response_image_path']
            
            # Skip if no response content
            if 'answer' not in qa_pair and 'image_path' not in qa_pair:
                continue
            
            qa_pairs.append(qa_pair)
        
        self.logger.info(f"Prepared {len(qa_pairs)} QA pairs for concept extraction")
        return qa_pairs
    
    def save_processed_data(self, data: Any, filename: str, format: str = 'json'):
        """
        Save processed data to file.
        
        Args:
            data: Data to save
            filename: Output filename
            format: File format ('json', 'csv', 'npy')
        """
        output_path = self.data_dir / "processed" / filename
        
        try:
            if format == 'json':
                with open(output_path, 'w') as f:
                    json.dump(data, f, indent=2, default=str)
            elif format == 'csv' and isinstance(data, pd.DataFrame):
                data.to_csv(output_path, index=False)
            elif format == 'npy' and isinstance(data, np.ndarray):
                np.save(output_path, data)
            else:
                raise ValueError(f"Unsupported format: {format}")
            
            self.logger.info(f"Saved processed data to {output_path}")
            
        except Exception as e:
            self.logger.error(f"Error saving data: {e}")
            raise
    
    def load_processed_data(self, filename: str, format: str = 'json') -> Any:
        """
        Load processed data from file.
        
        Args:
            filename: Input filename
            format: File format ('json', 'csv', 'npy')
            
        Returns:
            Loaded data
        """
        input_path = self.data_dir / "processed" / filename
        
        try:
            if format == 'json':
                with open(input_path, 'r') as f:
                    return json.load(f)
            elif format == 'csv':
                return pd.read_csv(input_path)
            elif format == 'npy':
                return np.load(input_path)
            else:
                raise ValueError(f"Unsupported format: {format}")
                
        except Exception as e:
            self.logger.error(f"Error loading data: {e}")
            raise
    
    def get_data_summary(self, questions_df: pd.DataFrame, responses_df: pd.DataFrame) -> Dict[str, Any]:
        """
        Generate summary statistics for the dataset.
        
        Args:
            questions_df: DataFrame with questions
            responses_df: DataFrame with responses
            
        Returns:
            Dictionary with summary statistics
        """
        summary = {
            'n_questions': len(questions_df),
            'n_students': responses_df['student_id'].nunique(),
            'n_responses': len(responses_df),
            'response_rate': len(responses_df) / (len(questions_df) * responses_df['student_id'].nunique()),
            'subjects': questions_df['subject'].value_counts().to_dict() if 'subject' in questions_df.columns else {},
            'difficulty_levels': questions_df['difficulty_level'].value_counts().to_dict() if 'difficulty_level' in questions_df.columns else {},
            'avg_responses_per_student': responses_df.groupby('student_id').size().mean(),
            'avg_responses_per_question': responses_df.groupby('question_id').size().mean()
        }
        
        # Add score statistics if available
        if 'score' in responses_df.columns:
            scores = responses_df['score'].dropna()
            summary['score_statistics'] = {
                'mean': scores.mean(),
                'std': scores.std(),
                'min': scores.min(),
                'max': scores.max(),
                'accuracy': (scores == 1).mean() if scores.max() == 1 else None
            }
        
        return summary
