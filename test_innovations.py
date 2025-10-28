#!/usr/bin/env python3
"""
Test script to verify all innovations are properly integrated
"""

import sys
import traceback

def test_imports():
    """Test all module imports"""
    print("Testing module imports...")
    try:
        from model import attention
        print("✓ attention.py imported successfully")
    except Exception as e:
        print(f"✗ Failed to import attention.py: {e}")
        return False
    
    try:
        from model import uv_refinement
        print("✓ uv_refinement.py imported successfully")
    except Exception as e:
        print(f"✗ Failed to import uv_refinement.py: {e}")
        return False
    
    try:
        from model import visibility_aware
        print("✓ visibility_aware.py imported successfully")
    except Exception as e:
        print(f"✗ Failed to import visibility_aware.py: {e}")
        return False
    
    try:
        from model import expression_landmarks
        print("✓ expression_landmarks.py imported successfully")
    except Exception as e:
        print(f"✗ Failed to import expression_landmarks.py: {e}")
        return False
    
    return True

def test_module_classes():
    """Test instantiation of key classes"""
    print("\nTesting module class instantiation...")
    
    try:
        from model.attention import MultiScaleFeatureFusion, ExpressionAttention, CBAM
        print("✓ Attention classes imported")
        
        # Test instantiation
        msf = MultiScaleFeatureFusion()
        expr_attn = ExpressionAttention(2048)
        cbam = CBAM(256)
        print("✓ Attention classes can be instantiated")
    except Exception as e:
        print(f"✗ Failed to instantiate attention classes: {e}")
        traceback.print_exc()
        return False
    
    try:
        from model.uv_refinement import UVPositionMapGenerator, UVTextureRefinementNet, AdaptiveTextureFusion
        print("✓ UV refinement classes imported")
        
        uvgen = UVPositionMapGenerator()
        uvrefine = UVTextureRefinementNet()
        texfuse = AdaptiveTextureFusion()
        print("✓ UV refinement classes can be instantiated")
    except Exception as e:
        print(f"✗ Failed to instantiate UV refinement classes: {e}")
        traceback.print_exc()
        return False
    
    try:
        from model.visibility_aware import VisibilityCalculator
        print("✓ Visibility calculator imported")
        
        viscalc = VisibilityCalculator()
        print("✓ Visibility calculator can be instantiated")
    except Exception as e:
        print(f"✗ Failed to instantiate visibility calculator: {e}")
        traceback.print_exc()
        return False
    
    try:
        from model.expression_landmarks import ExpressionAdaptiveLandmarkRefiner
        print("✓ Expression landmark refiner imported")
        
        expr_refiner = ExpressionAdaptiveLandmarkRefiner()
        print("✓ Expression landmark refiner can be instantiated")
    except Exception as e:
        print(f"✗ Failed to instantiate expression landmark refiner: {e}")
        traceback.print_exc()
        return False
    
    return True

def test_main_modules():
    """Test main recon and networks modules"""
    print("\nTesting main modules...")
    
    try:
        from model import networks
        print("✓ networks.py imported successfully")
    except Exception as e:
        print(f"✗ Failed to import networks.py: {e}")
        traceback.print_exc()
        return False
    
    try:
        from model import recon
        print("✓ recon.py imported successfully")
    except Exception as e:
        print(f"✗ Failed to import recon.py: {e}")
        traceback.print_exc()
        return False
    
    return True

def main():
    print("="*60)
    print("3DDFA-V3 Innovations Integration Test")
    print("="*60)
    
    success = True
    
    # Test imports
    if not test_imports():
        success = False
        print("\n⚠ Some module imports failed")
    
    # Test class instantiation
    if not test_module_classes():
        success = False
        print("\n⚠ Some class instantiations failed")
    
    # Test main modules
    if not test_main_modules():
        success = False
        print("\n⚠ Main module imports failed")
    
    print("\n" + "="*60)
    if success:
        print("✅ All tests passed! Innovations are properly integrated.")
    else:
        print("❌ Some tests failed. Please check the errors above.")
    print("="*60)
    
    return 0 if success else 1

if __name__ == '__main__':
    sys.exit(main())
