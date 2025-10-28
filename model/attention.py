"""
Multi-Scale Attention Module for Enhanced Feature Extraction
Inspired by:
- DECA: https://github.com/yfeng95/DECA (decalib/deca.py, lines 50-80)
- CBAM: https://github.com/Jongchan/attention-module
- Deep3DFaceRecon_pytorch: https://github.com/sicxu/Deep3DFaceRecon_pytorch

Innovation 1: Multi-Scale Feature Fusion with Attention Mechanism
Principle: Integrates spatial and channel attention to focus on discriminative facial features
across multiple scales, improving detail capture for expressions and facial parts.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ChannelAttention(nn.Module):
    """
    Channel Attention Module
    Adapted from CBAM and integrated with DECA's feature processing approach
    """
    def __init__(self, in_channels, reduction=16):
        super(ChannelAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        
        self.fc = nn.Sequential(
            nn.Conv2d(in_channels, in_channels // reduction, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels // reduction, in_channels, 1, bias=False)
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = self.fc(self.avg_pool(x))
        max_out = self.fc(self.max_pool(x))
        out = avg_out + max_out
        return self.sigmoid(out)


class SpatialAttention(nn.Module):
    """
    Spatial Attention Module
    Helps focus on important facial regions (eyes, nose, mouth) for reconstruction
    """
    def __init__(self, kernel_size=7):
        super(SpatialAttention, self).__init__()
        padding = (kernel_size - 1) // 2
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        out = torch.cat([avg_out, max_out], dim=1)
        out = self.conv(out)
        return self.sigmoid(out)


class CBAM(nn.Module):
    """
    Convolutional Block Attention Module
    Sequentially applies channel and spatial attention
    """
    def __init__(self, in_channels, reduction=16, kernel_size=7):
        super(CBAM, self).__init__()
        self.channel_attention = ChannelAttention(in_channels, reduction)
        self.spatial_attention = SpatialAttention(kernel_size)

    def forward(self, x):
        out = x * self.channel_attention(x)
        out = out * self.spatial_attention(out)
        return out


class MultiScaleFeatureFusion(nn.Module):
    """
    Multi-Scale Feature Fusion Module
    Inspired by DECA's multi-scale feature processing and Deep3DFaceRecon's hierarchical features
    
    Source: 
    - DECA: decalib/deca.py, E_flame class, lines 50-80
    - Deep3DFaceRecon: models/networks.py, define_net_recon, lines 100-150
    
    Principle: Extracts and fuses features at multiple scales with attention guidance
    to capture both coarse face shape and fine-grained details (wrinkles, expressions)
    
    Impact: Improves reconstruction quality for extreme expressions and subtle features
    by adaptively weighting different scale features based on their importance
    """
    def __init__(self, channels_list=[256, 512, 1024, 2048], out_channels=2048):
        super(MultiScaleFeatureFusion, self).__init__()
        
        # Attention modules for each scale
        self.attentions = nn.ModuleList([
            CBAM(ch) for ch in channels_list
        ])
        
        # Upsampling and projection layers
        self.upsample_layers = nn.ModuleList()
        self.projection_layers = nn.ModuleList()
        
        for ch in channels_list:
            self.projection_layers.append(
                nn.Conv2d(ch, out_channels, 1, bias=False)
            )
        
        # Final fusion layer
        self.fusion = nn.Sequential(
            nn.Conv2d(out_channels * len(channels_list), out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
        
    def forward(self, features_list):
        """
        Args:
            features_list: List of feature maps at different scales
                          [layer1_feat, layer2_feat, layer3_feat, layer4_feat]
        Returns:
            Fused feature map with attention
        """
        attended_features = []
        target_size = features_list[-1].shape[2:]  # Use last layer's spatial size
        
        for i, (feat, attention) in enumerate(zip(features_list, self.attentions)):
            # Apply attention
            attended = attention(feat)
            attended = attended * feat
            
            # Project to common channel dimension
            projected = self.projection_layers[i](attended)
            
            # Resize to common spatial size
            if projected.shape[2:] != target_size:
                projected = F.interpolate(projected, size=target_size, 
                                         mode='bilinear', align_corners=False)
            
            attended_features.append(projected)
        
        # Concatenate and fuse
        concat_features = torch.cat(attended_features, dim=1)
        fused = self.fusion(concat_features)
        
        return fused


class ExpressionAttention(nn.Module):
    """
    Expression-Aware Attention Module
    Specifically designed to enhance expression-related features
    
    Inspired by FaceScape's expression-specific processing
    """
    def __init__(self, in_channels, num_expressions=64):
        super(ExpressionAttention, self).__init__()
        
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.expression_encoder = nn.Sequential(
            nn.Conv2d(in_channels, in_channels // 4, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels // 4, num_expressions, 1)
        )
        
        self.expression_decoder = nn.Sequential(
            nn.Conv2d(num_expressions, in_channels // 4, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels // 4, in_channels, 1),
            nn.Sigmoid()
        )
        
    def forward(self, x):
        # Extract expression features
        pooled = self.global_pool(x)
        expr_code = self.expression_encoder(pooled)
        
        # Generate attention weights based on expression
        attention = self.expression_decoder(expr_code)
        
        return x * attention, expr_code.squeeze()
