"""
LLM-based concept extraction from student answers.
Supports both text and image inputs using Ollama/LLaMA models.
"""

import json
import logging
from typing import List, Dict, Any, Optional, Union
import requests
import base64
from PIL import Image
import io
import pytesseract

class LLMConceptExtractor:
    def __init__(self, model_name: str = "llama3.2:3b", ollama_url: str = "http://localhost:11434"):
        """
        Initialize the LLM concept extractor.
        
        Args:
            model_name: Name of the Ollama model to use
            ollama_url: URL of the Ollama server
        """
        self.model_name = model_name
        self.ollama_url = ollama_url
        self.logger = logging.getLogger(__name__)
        
    def _call_ollama(self, prompt: str, system_prompt: str = None) -> str:
        """Call Ollama API with the given prompt."""
        try:
            payload = {
                "model": self.model_name,
                "prompt": prompt,
                "stream": False
            }
            
            if system_prompt:
                payload["system"] = system_prompt
                
            response = requests.post(
                f"{self.ollama_url}/api/generate",
                json=payload,
                timeout=60
            )
            
            if response.status_code == 200:
                return response.json().get("response", "")
            else:
                self.logger.error(f"Ollama API error: {response.status_code}")
                return ""
                
        except Exception as e:
            self.logger.error(f"Error calling Ollama: {e}")
            return ""
    
    def extract_text_from_image(self, image_path: str) -> str:
        """Extract text from image using enhanced OCR with preprocessing."""
        try:
            import cv2
            
            # Load and preprocess image
            image = cv2.imread(image_path)
            if image is None:
                # Fallback to PIL
                pil_image = Image.open(image_path)
                text = pytesseract.image_to_string(pil_image, config='--psm 6')
                return text.strip()
            
            # Convert to grayscale
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            
            # Apply noise reduction
            denoised = cv2.medianBlur(gray, 3)
            
            # Apply adaptive thresholding
            thresh = cv2.adaptiveThreshold(
                denoised, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2
            )
            
            # Morphological operations to clean up
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
            cleaned = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
            
            # OCR with multiple configurations
            configs = [
                '--psm 6',  # Uniform block of text
                '--psm 8',  # Single word
                '--psm 13', # Raw line
                '--psm 4'   # Single column
            ]
            
            best_text = ""
            max_confidence = 0
            
            for config in configs:
                try:
                    # Get OCR data with confidence
                    data = pytesseract.image_to_data(cleaned, config=config, output_type=pytesseract.Output.DICT)
                    
                    # Calculate average confidence
                    confidences = [int(conf) for conf in data['conf'] if int(conf) > 0]
                    if confidences:
                        avg_confidence = sum(confidences) / len(confidences)
                        
                        if avg_confidence > max_confidence:
                            max_confidence = avg_confidence
                            text = pytesseract.image_to_string(cleaned, config=config)
                            if text.strip():
                                best_text = text.strip()
                except:
                    continue
            
            # If no good OCR result, try original image
            if not best_text or max_confidence < 30:
                pil_image = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
                best_text = pytesseract.image_to_string(pil_image, config='--psm 6')
            
            return best_text.strip()
            
        except Exception as e:
            self.logger.error(f"Error extracting text from image: {e}")
            # Final fallback
            try:
                image = Image.open(image_path)
                text = pytesseract.image_to_string(image)
                return text.strip()
            except:
                return ""
    
    def extract_concepts_from_text(self, question: str, answer: str) -> List[str]:
        """
        Extract educational concepts from a text-based student answer.
        
        Args:
            question: The original question
            answer: Student's text answer
            
        Returns:
            List of extracted concepts
        """
        system_prompt = """You are an educational assessment expert. Your task is to identify the key educational concepts that a student demonstrates understanding of in their answer.

Focus on:
- Mathematical concepts (algebra, geometry, calculus, etc.)
- Scientific principles (physics laws, chemistry concepts, biology processes)
- Problem-solving strategies
- Reasoning patterns
- Subject-specific terminology and methods

Return only a JSON list of concept names, each as a short phrase (2-4 words max).
Example: ["linear equations", "graphing skills", "algebraic manipulation"]"""

        prompt = f"""Question: {question}

Student Answer: {answer}

Extract the educational concepts demonstrated in this answer. Return as JSON list only."""

        response = self._call_ollama(prompt, system_prompt)
        
        try:
            # Try to parse JSON response
            concepts = json.loads(response)
            if isinstance(concepts, list):
                return [str(concept).lower().strip() for concept in concepts]
        except:
            # Fallback: extract concepts using keyword matching
            return self._fallback_concept_extraction(question, answer)
        
        return []
    
    def extract_concepts_from_image(self, question: str, image_path: str) -> List[str]:
        """
        Extract concepts from an image-based student answer using vision model.
        
        Args:
            question: The original question
            image_path: Path to the image containing student's answer
            
        Returns:
            List of extracted concepts
        """
        # Try vision model first if available
        if "vision" in self.model_name.lower():
            return self._extract_concepts_with_vision(question, image_path)
        
        # Fallback to OCR + text analysis
        extracted_text = self.extract_text_from_image(image_path)
        
        if not extracted_text:
            self.logger.warning(f"No text extracted from image: {image_path}")
            return []
        
        return self.extract_concepts_from_text(question, extracted_text)
    
    def _extract_concepts_with_vision(self, question: str, image_path: str) -> List[str]:
        """Extract concepts using vision model directly."""
        try:
            # Encode image to base64
            with open(image_path, "rb") as image_file:
                image_data = base64.b64encode(image_file.read()).decode('utf-8')
            
            system_prompt = """You are an educational assessment expert analyzing student work. 
            Look at this student's visual response and identify the educational concepts they demonstrate.
            
            Focus on:
            - Mathematical concepts and methods shown
            - Problem-solving strategies used
            - Visual reasoning and diagrams
            - Scientific principles demonstrated
            
            Return only a JSON list of concept names."""
            
            prompt = f"""Question: {question}

            Analyze the student's visual work in the image and extract the educational concepts demonstrated.
            Return as JSON list only."""
            
            payload = {
                "model": self.model_name,
                "prompt": prompt,
                "system": system_prompt,
                "images": [image_data],
                "stream": False
            }
            
            response = requests.post(
                f"{self.ollama_url}/api/generate",
                json=payload,
                timeout=120
            )
            
            if response.status_code == 200:
                result = response.json().get("response", "")
                try:
                    concepts = json.loads(result)
                    if isinstance(concepts, list):
                        return [str(concept).lower().strip() for concept in concepts]
                except:
                    pass
            
        except Exception as e:
            self.logger.error(f"Vision model extraction failed: {e}")
        
        # Fallback to OCR method
        return self._extract_concepts_with_ocr_fallback(question, image_path)
    
    def _extract_concepts_with_ocr_fallback(self, question: str, image_path: str) -> List[str]:
        """Fallback OCR method."""
        extracted_text = self.extract_text_from_image(image_path)
        if extracted_text:
            return self.extract_concepts_from_text(question, extracted_text)
        return []
    
    def _fallback_concept_extraction(self, question: str, answer: str) -> List[str]:
        """Fallback method for concept extraction using keyword matching."""
        concepts = []
        
        # Mathematical concepts
        math_keywords = {
            "equation": "solving equations",
            "graph": "graphing skills",
            "derivative": "calculus derivatives",
            "integral": "calculus integrals",
            "function": "function analysis",
            "algebra": "algebraic manipulation",
            "geometry": "geometric reasoning",
            "triangle": "triangle properties",
            "circle": "circle properties",
            "probability": "probability theory",
            "statistics": "statistical analysis"
        }
        
        # Science concepts
        science_keywords = {
            "force": "force analysis",
            "energy": "energy conservation",
            "momentum": "momentum conservation",
            "velocity": "kinematics",
            "acceleration": "kinematics",
            "atom": "atomic structure",
            "molecule": "molecular structure",
            "reaction": "chemical reactions",
            "cell": "cell biology",
            "dna": "genetics"
        }
        
        # Combine all keywords
        all_keywords = {**math_keywords, **science_keywords}
        
        # Check for keywords in question and answer
        text_to_check = (question + " " + answer).lower()
        
        for keyword, concept in all_keywords.items():
            if keyword in text_to_check:
                concepts.append(concept)
        
        return list(set(concepts))  # Remove duplicates
    
    def batch_extract_concepts(self, qa_pairs: List[Dict[str, Any]]) -> Dict[str, List[str]]:
        """
        Extract concepts from multiple question-answer pairs.
        
        Args:
            qa_pairs: List of dictionaries with 'question', 'answer', and optionally 'image_path'
            
        Returns:
            Dictionary mapping question IDs to concept lists
        """
        results = {}
        
        for i, qa_pair in enumerate(qa_pairs):
            question_id = qa_pair.get('id', f'q_{i}')
            question = qa_pair['question']
            
            if 'image_path' in qa_pair:
                concepts = self.extract_concepts_from_image(question, qa_pair['image_path'])
            else:
                answer = qa_pair['answer']
                concepts = self.extract_concepts_from_text(question, answer)
            
            results[question_id] = concepts
            self.logger.info(f"Extracted {len(concepts)} concepts for question {question_id}")
        
        return results
    
    def get_concept_taxonomy(self, concepts: List[str]) -> Dict[str, List[str]]:
        """
        Organize concepts into a hierarchical taxonomy.
        
        Args:
            concepts: List of all extracted concepts
            
        Returns:
            Dictionary organizing concepts by subject area
        """
        taxonomy = {
            "mathematics": [],
            "physics": [],
            "chemistry": [],
            "biology": [],
            "general": []
        }
        
        # Classification keywords
        math_terms = ["equation", "algebra", "calculus", "geometry", "graph", "function", "derivative", "integral"]
        physics_terms = ["force", "energy", "momentum", "velocity", "acceleration", "wave", "electric"]
        chemistry_terms = ["atom", "molecule", "reaction", "bond", "element", "compound"]
        biology_terms = ["cell", "dna", "gene", "organism", "evolution", "ecosystem"]
        
        for concept in concepts:
            concept_lower = concept.lower()
            
            if any(term in concept_lower for term in math_terms):
                taxonomy["mathematics"].append(concept)
            elif any(term in concept_lower for term in physics_terms):
                taxonomy["physics"].append(concept)
            elif any(term in concept_lower for term in chemistry_terms):
                taxonomy["chemistry"].append(concept)
            elif any(term in concept_lower for term in biology_terms):
                taxonomy["biology"].append(concept)
            else:
                taxonomy["general"].append(concept)
        
        return taxonomy
