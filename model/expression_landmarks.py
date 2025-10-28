"""
Expression-Adaptive Landmark Refinement with Geometric Constraints
Inspired by:
- 3DDFA-V2: https://github.com/cleardusk/3DDFA_V2 (dense alignment)
- FaceScape: Expression-specific constraints
- PRNet: Position map regression with constraints

Innovation 4: Expression-Adaptive Landmark Refinement with Geometric Constraints
Principle: Adds expression-specific geometric constraints to landmark detection that adapt
based on detected expression intensity (open mouth, closed eyes, etc.)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class ExpressionClassifier(nn.Module):
    """
    Expression Intensity Classifier
    
    Classifies facial expressions into categories and computes intensity scores
    Used to adapt landmark constraints based on expression
    """
    def __init__(self, input_dim=64):
        super(ExpressionClassifier, self).__init__()
        
        # Expression types: neutral, smile, open_mouth, eye_closed, frown, surprise
        self.num_expressions = 6
        
        self.classifier = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(128, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(64, self.num_expressions)
        )
        
    def forward(self, expression_params):
        """
        Classify expression and compute intensity
        
        Args:
            expression_params: (B, 64) Expression parameters
            
        Returns:
            expression_logits: (B, num_expressions) Expression classification logits
            expression_intensity: (B, num_expressions) Expression intensity [0, 1]
        """
        logits = self.classifier(expression_params)
        intensity = torch.sigmoid(logits)
        
        return logits, intensity


class GeometricConstraints:
    """
    Expression-Specific Geometric Constraints for Landmarks
    
    Source: Inspired by FaceScape's expression constraints and 3DDFA-V2's dense alignment
    
    Principle: Defines geometric rules for different expressions (e.g., mouth width
    increases when smiling, eye landmarks move closer when closing eyes)
    
    Impact: Ensures landmark predictions are geometrically plausible for the detected
    expression, reducing artifacts in extreme expressions
    """
    
    @staticmethod
    def mouth_opening_constraint(landmarks, expression_intensity):
        """
        Apply constraint for mouth opening
        
        Args:
            landmarks: (B, 68, 2) Facial landmarks
            expression_intensity: (B,) Mouth opening intensity [0, 1]
            
        Returns:
            constrained_landmarks: (B, 68, 2) Constrained landmarks
        """
        # Mouth landmarks indices (inner mouth contour): 60-67
        # Increase vertical distance when mouth is open
        mouth_top_idx = [61, 62, 63]  # Upper inner lip
        mouth_bottom_idx = [65, 66, 67]  # Lower inner lip
        
        # Compute current mouth opening
        batch_size = landmarks.shape[0]
        constrained = landmarks.clone()
        
        for b in range(batch_size):
            if expression_intensity[b] > 0.3:  # Significant mouth opening
                # Expand mouth opening proportional to intensity
                mouth_center_y = (landmarks[b, mouth_top_idx, 1].mean() + 
                                 landmarks[b, mouth_bottom_idx, 1].mean()) / 2
                
                # Move upper lip up and lower lip down
                scale = 1.0 + 0.3 * expression_intensity[b]
                constrained[b, mouth_top_idx, 1] = (
                    mouth_center_y - (mouth_center_y - landmarks[b, mouth_top_idx, 1]) * scale
                )
                constrained[b, mouth_bottom_idx, 1] = (
                    mouth_center_y + (landmarks[b, mouth_bottom_idx, 1] - mouth_center_y) * scale
                )
        
        return constrained
    
    @staticmethod
    def eye_closing_constraint(landmarks, expression_intensity):
        """
        Apply constraint for eye closing
        
        Args:
            landmarks: (B, 68, 2) Facial landmarks
            expression_intensity: (B,) Eye closing intensity [0, 1]
            
        Returns:
            constrained_landmarks: (B, 68, 2) Constrained landmarks
        """
        # Eye landmarks indices
        # Right eye: 36-41, Left eye: 42-47
        right_eye_top = [37, 38]
        right_eye_bottom = [40, 41]
        left_eye_top = [43, 44]
        left_eye_bottom = [46, 47]
        
        batch_size = landmarks.shape[0]
        constrained = landmarks.clone()
        
        for b in range(batch_size):
            if expression_intensity[b] > 0.3:  # Significant eye closing
                # Reduce eye opening proportional to intensity
                scale = 1.0 - 0.7 * expression_intensity[b]
                
                # Right eye
                right_center_y = (landmarks[b, right_eye_top, 1].mean() + 
                                 landmarks[b, right_eye_bottom, 1].mean()) / 2
                constrained[b, right_eye_top, 1] = (
                    right_center_y - (right_center_y - landmarks[b, right_eye_top, 1]) * scale
                )
                constrained[b, right_eye_bottom, 1] = (
                    right_center_y + (landmarks[b, right_eye_bottom, 1] - right_center_y) * scale
                )
                
                # Left eye
                left_center_y = (landmarks[b, left_eye_top, 1].mean() + 
                                landmarks[b, left_eye_bottom, 1].mean()) / 2
                constrained[b, left_eye_top, 1] = (
                    left_center_y - (left_center_y - landmarks[b, left_eye_top, 1]) * scale
                )
                constrained[b, left_eye_bottom, 1] = (
                    left_center_y + (landmarks[b, left_eye_bottom, 1] - left_center_y) * scale
                )
        
        return constrained
    
    @staticmethod
    def smile_constraint(landmarks, expression_intensity):
        """
        Apply constraint for smiling expression
        
        Args:
            landmarks: (B, 68, 2) Facial landmarks
            expression_intensity: (B,) Smile intensity [0, 1]
            
        Returns:
            constrained_landmarks: (B, 68, 2) Constrained landmarks
        """
        # Mouth corners: 48 (right), 54 (left)
        # Widen mouth horizontally when smiling
        mouth_right_corner = 48
        mouth_left_corner = 54
        
        batch_size = landmarks.shape[0]
        constrained = landmarks.clone()
        
        for b in range(batch_size):
            if expression_intensity[b] > 0.3:  # Significant smile
                mouth_center_x = (landmarks[b, mouth_right_corner, 0] + 
                                 landmarks[b, mouth_left_corner, 0]) / 2
                
                # Widen mouth proportional to smile intensity
                scale = 1.0 + 0.2 * expression_intensity[b]
                constrained[b, mouth_right_corner, 0] = (
                    mouth_center_x - (mouth_center_x - landmarks[b, mouth_right_corner, 0]) * scale
                )
                constrained[b, mouth_left_corner, 0] = (
                    mouth_center_x + (landmarks[b, mouth_left_corner, 0] - mouth_center_x) * scale
                )
        
        return constrained


class ExpressionAdaptiveLandmarkRefiner(nn.Module):
    """
    Expression-Adaptive Landmark Refinement Module
    
    Source: Integrates concepts from 3DDFA-V2 (dense alignment) and FaceScape
    
    Principle: Analyzes expression parameters to determine expression type and intensity,
    then applies appropriate geometric constraints to refine landmark predictions
    
    Impact: Produces more accurate landmarks for extreme expressions by incorporating
    domain knowledge about facial anatomy and expression dynamics. Particularly effective
    for open mouth, closed eyes, and strong smile expressions.
    """
    def __init__(self):
        super(ExpressionAdaptiveLandmarkRefiner, self).__init__()
        
        self.expression_classifier = ExpressionClassifier(input_dim=64)
        self.constraints = GeometricConstraints()
        
        # Expression type indices
        self.EXPR_NEUTRAL = 0
        self.EXPR_SMILE = 1
        self.EXPR_OPEN_MOUTH = 2
        self.EXPR_EYE_CLOSED = 3
        self.EXPR_FROWN = 4
        self.EXPR_SURPRISE = 5
        
    def analyze_expression(self, expression_params):
        """
        Analyze expression parameters to determine type and intensity
        
        Args:
            expression_params: (B, 64) Expression parameters from 3DMM
            
        Returns:
            expression_type: (B,) Dominant expression type
            expression_intensity: (B, num_expressions) Intensity for each expression
        """
        # Simple heuristic-based analysis using expression parameters
        # In practice, you could train the classifier on labeled data
        batch_size = expression_params.shape[0]
        device = expression_params.device
        
        # Mouth opening: positive values in params [0-20]
        mouth_open_score = torch.relu(expression_params[:, 0:20]).sum(dim=1) / 20.0
        
        # Eye closing: specific params [20-30]
        eye_close_score = torch.relu(expression_params[:, 20:30]).sum(dim=1) / 10.0
        
        # Smile: mouth width related params [30-40]
        smile_score = torch.relu(expression_params[:, 30:40]).sum(dim=1) / 10.0
        
        # Combine into intensity vector
        intensity = torch.stack([
            torch.zeros(batch_size, device=device),  # neutral
            smile_score,
            mouth_open_score,
            eye_close_score,
            torch.zeros(batch_size, device=device),  # frown (not analyzed)
            torch.zeros(batch_size, device=device),  # surprise (not analyzed)
        ], dim=1)
        
        intensity = torch.sigmoid(intensity * 2.0)  # Normalize to [0, 1]
        expression_type = torch.argmax(intensity, dim=1)
        
        return expression_type, intensity
    
    def forward(self, landmarks, expression_params):
        """
        Refine landmarks based on expression analysis
        
        Args:
            landmarks: (B, N, 2) Facial landmarks (68, 106, or 134 points)
            expression_params: (B, 64) Expression parameters
            
        Returns:
            refined_landmarks: (B, N, 2) Refined landmarks
            expression_info: Dict with expression analysis results
        """
        if landmarks.shape[1] != 68:
            # Constraints currently only defined for 68-point landmarks
            return landmarks, {}
        
        # Analyze expression
        expr_type, expr_intensity = self.analyze_expression(expression_params)
        
        # Apply appropriate constraints based on expression
        refined = landmarks.clone()
        
        # Apply mouth opening constraint
        refined = self.constraints.mouth_opening_constraint(
            refined, expr_intensity[:, self.EXPR_OPEN_MOUTH]
        )
        
        # Apply eye closing constraint
        refined = self.constraints.eye_closing_constraint(
            refined, expr_intensity[:, self.EXPR_EYE_CLOSED]
        )
        
        # Apply smile constraint
        refined = self.constraints.smile_constraint(
            refined, expr_intensity[:, self.EXPR_SMILE]
        )
        
        expression_info = {
            'expression_type': expr_type,
            'expression_intensity': expr_intensity
        }
        
        return refined, expression_info
