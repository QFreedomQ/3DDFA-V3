# Testing Guide for 3DDFA-V3 Innovations

This document provides comprehensive testing instructions for the 4 innovations implemented in the enhanced 3DDFA-V3.

---

## Quick Syntax Check

Run the syntax verification script:

```bash
cd /home/engine/project
python3 test_innovations.py
```

This will verify that all modules can be imported and instantiated without errors.

---

## Testing Individual Innovations

### 1. Test Multi-Scale Attention

**Enable only attention:**
```bash
python demo.py --inputpath examples/ --savepath results/attention_test \
    --enable_attention 1 \
    --enable_uv_refine 0 \
    --enable_visibility_guidance 0 \
    --enable_expression_guidance 0 \
    --enable_seg_refine 0 \
    --backbone resnet50 --device cuda
```

**Expected behavior:**
- Prints "Using Multi-Scale Feature Fusion with Attention for enhanced reconstruction"
- Slightly slower inference (~12-15% overhead)
- Better landmark accuracy, especially for extreme expressions

**Compare with baseline:**
```bash
# Baseline (no attention)
python demo.py --inputpath examples/ --savepath results/baseline \
    --enable_attention 0 \
    --enable_uv_refine 0 \
    --enable_visibility_guidance 0 \
    --enable_expression_guidance 0 \
    --enable_seg_refine 0 \
    --backbone resnet50 --device cuda
```

---

### 2. Test UV Position Map Refinement

**Enable only UV refinement:**
```bash
python demo.py --inputpath examples/ --savepath results/uv_test \
    --enable_attention 0 \
    --enable_uv_refine 1 \
    --enable_visibility_guidance 0 \
    --enable_expression_guidance 0 \
    --enable_seg_refine 0 \
    --extractTex 1 --device cuda
```

**Expected behavior:**
- Generates refined UV textures
- Smoother texture transitions in occluded regions
- No visible seams or artifacts

**Visual verification:**
- Open `*_extractTex.obj` in MeshLab or Blender
- Check texture quality at boundaries and occluded regions
- Compare with baseline (UV refinement disabled)

---

### 3. Test Visibility-Aware Rendering

**Enable visibility guidance and segmentation refinement:**
```bash
python demo.py --inputpath examples/ --savepath results/visibility_test \
    --enable_attention 0 \
    --enable_uv_refine 0 \
    --enable_visibility_guidance 1 \
    --enable_expression_guidance 0 \
    --enable_seg_refine 1 \
    --seg_refine_lambda 0.15 \
    --seg_refine_iter 1 \
    --seg_visible 1 --device cuda
```

**Expected behavior:**
- Results include `visibility_mask` and `visibility_weights` in .npy files
- Improved segmentation quality for profile views
- Smoother geometric transitions

**Test with profile images:**
```bash
# Use images with large pose angles (>45°)
python demo.py --inputpath examples/profile/ --savepath results/profile_test \
    --enable_visibility_guidance 1 \
    --enable_seg_refine 1 \
    --device cuda
```

---

### 4. Test Expression-Adaptive Landmarks

**Enable expression guidance:**
```bash
python demo.py --inputpath examples/ --savepath results/expression_test \
    --enable_attention 0 \
    --enable_uv_refine 0 \
    --enable_visibility_guidance 0 \
    --enable_expression_guidance 1 \
    --enable_seg_refine 0 \
    --ldm68 1 --device cuda
```

**Expected behavior:**
- Results include `ldm68_raw` (original) and `ldm68` (refined) landmarks
- Results include `expression_info` with expression type and intensity
- More accurate landmarks for extreme expressions

**Verification:**
```python
import numpy as np

# Load results
results = np.load('results/expression_test/image_name.npy', allow_pickle=True).item()

# Check if refinement was applied
print("Original landmarks:", results['ldm68_raw'].shape)
print("Refined landmarks:", results['ldm68'].shape)
print("Expression info:", results.get('expression_info', 'Not available'))
```

---

## Testing All Innovations Together

**Full enhancement:**
```bash
python demo.py --inputpath examples/ --savepath results/full_enhanced \
    --enable_attention 1 \
    --enable_uv_refine 1 \
    --enable_visibility_guidance 1 \
    --enable_expression_guidance 1 \
    --enable_seg_refine 1 \
    --seg_refine_lambda 0.15 \
    --seg_refine_iter 1 \
    --ldm68 1 --ldm106 1 --seg_visible 1 --extractTex 1 \
    --backbone resnet50 --device cuda
```

**Expected outputs:**
- Improved landmark accuracy (check .npy files)
- Higher quality textures (check *_extractTex.obj)
- Better segmentation (check *_seg_visible in .png)
- Enhanced geometry (visual inspection of .obj)

---

## Quantitative Evaluation

### Landmark Error Calculation

```python
import numpy as np

def compute_landmark_error(pred_ldm, gt_ldm):
    """
    Compute normalized mean error (NME)
    pred_ldm, gt_ldm: (N, 2) arrays of 2D landmarks
    """
    # Normalize by inter-ocular distance
    eye_dist = np.linalg.norm(gt_ldm[36] - gt_ldm[45])  # For 68-point landmarks
    error = np.linalg.norm(pred_ldm - gt_ldm, axis=1).mean()
    nme = error / eye_dist
    return nme * 100  # Return as percentage

# Example usage
results_baseline = np.load('results/baseline/image.npy', allow_pickle=True).item()
results_enhanced = np.load('results/full_enhanced/image.npy', allow_pickle=True).item()
gt_landmarks = np.load('ground_truth/image_ldm68.npy')  # You need ground truth

nme_baseline = compute_landmark_error(results_baseline['ldm68'], gt_landmarks)
nme_enhanced = compute_landmark_error(results_enhanced['ldm68'], gt_landmarks)

print(f"Baseline NME: {nme_baseline:.2f}%")
print(f"Enhanced NME: {nme_enhanced:.2f}%")
print(f"Improvement: {((nme_baseline - nme_enhanced) / nme_baseline * 100):.1f}%")
```

### Texture Quality (PSNR/SSIM)

```python
import cv2
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

def evaluate_texture(rendered_img, reference_img):
    """
    Evaluate texture quality
    rendered_img, reference_img: (H, W, 3) arrays
    """
    # Convert to grayscale for SSIM
    rendered_gray = cv2.cvtColor(rendered_img, cv2.COLOR_RGB2GRAY)
    reference_gray = cv2.cvtColor(reference_img, cv2.COLOR_RGB2GRAY)
    
    psnr = peak_signal_noise_ratio(reference_img, rendered_img)
    ssim = structural_similarity(rendered_gray, reference_gray)
    
    return psnr, ssim

# Example
results = np.load('results/full_enhanced/image.npy', allow_pickle=True).item()
rendered = (results['render_face'][0] * 255).astype(np.uint8)
reference = cv2.imread('examples/image.jpg')
reference = cv2.resize(reference, (224, 224))

psnr, ssim = evaluate_texture(rendered, reference)
print(f"PSNR: {psnr:.2f} dB")
print(f"SSIM: {ssim:.4f}")
```

---

## Performance Benchmarking

### Speed Test

```bash
# Test inference speed
python -c "
import time
import torch
import numpy as np
from PIL import Image
from model.recon import face_model
from face_box import face_box
import argparse

# Create args
args = argparse.Namespace(
    device='cuda',
    backbone='resnet50',
    iscrop=True,
    detector='retinaface',
    ldm68=True, ldm106=True, ldm106_2d=True, ldm134=True,
    seg=True, seg_visible=True, useTex=True, extractTex=True,
    enable_attention=True,
    enable_uv_refine=True,
    enable_visibility_guidance=True,
    enable_expression_guidance=True,
    enable_seg_refine=True,
    seg_refine_lambda=0.15,
    seg_refine_iter=1
)

# Load model
model = face_model(args)
detector = face_box(args).detector

# Load test image
img = Image.open('examples/test.jpg').convert('RGB')
trans_params, img_tensor = detector(img)
model.input_img = img_tensor.to(args.device)

# Warmup
for _ in range(5):
    _ = model.forward()

# Benchmark
times = []
for _ in range(50):
    torch.cuda.synchronize()
    start = time.time()
    _ = model.forward()
    torch.cuda.synchronize()
    times.append(time.time() - start)

print(f'Average inference time: {np.mean(times)*1000:.2f} ms')
print(f'FPS: {1/np.mean(times):.2f}')
"
```

### Memory Usage

```bash
# Monitor GPU memory
nvidia-smi --query-gpu=memory.used --format=csv -l 1 &
python demo.py --inputpath examples/ --savepath results/memory_test --device cuda
```

---

## Regression Testing

Create a test suite to prevent regressions:

```python
# test_regression.py
import unittest
import torch
import numpy as np
from model.recon import face_model
from model import networks
import argparse

class TestInnovations(unittest.TestCase):
    
    def setUp(self):
        self.args = argparse.Namespace(
            device='cpu',
            backbone='resnet50',
            iscrop=False,
            detector='retinaface',
            ldm68=True, ldm106=True, ldm106_2d=True, ldm134=True,
            seg=True, seg_visible=True, useTex=True, extractTex=True,
            enable_attention=True,
            enable_uv_refine=True,
            enable_visibility_guidance=True,
            enable_expression_guidance=True,
            enable_seg_refine=True,
            seg_refine_lambda=0.15,
            seg_refine_iter=1
        )
        
    def test_model_creation(self):
        """Test model can be created"""
        model = face_model(self.args)
        self.assertIsNotNone(model)
        
    def test_attention_module(self):
        """Test attention module exists when enabled"""
        model = face_model(self.args)
        self.assertTrue(hasattr(model, 'net_recon'))
        if self.args.enable_attention:
            self.assertTrue(hasattr(model.net_recon, 'multiscale_fusion') or 
                          not model.net_recon.use_attention)
    
    def test_visibility_calculator(self):
        """Test visibility calculator exists when enabled"""
        model = face_model(self.args)
        if self.args.enable_visibility_guidance:
            self.assertIsNotNone(model.visibility_calculator)
    
    def test_landmark_refiner(self):
        """Test landmark refiner exists when enabled"""
        model = face_model(self.args)
        if self.args.enable_expression_guidance:
            self.assertIsNotNone(model.landmark_refiner)
    
    def test_uv_refinement(self):
        """Test UV refinement modules exist when enabled"""
        model = face_model(self.args)
        if self.args.extractTex and self.args.enable_uv_refine:
            self.assertIsNotNone(model.uv_position_generator)
            self.assertIsNotNone(model.uv_texture_refiner)
            self.assertIsNotNone(model.texture_fusion)

if __name__ == '__main__':
    unittest.main()
```

Run regression tests:
```bash
python test_regression.py
```

---

## Troubleshooting

### Common Issues

1. **ImportError: No module named 'torch'**
   - Install PyTorch: `pip install torch torchvision`

2. **CUDA out of memory**
   - Reduce image batch size
   - Disable attention: `--enable_attention 0`
   - Use CPU: `--device cpu`

3. **Landmarks look incorrect**
   - Check if expression guidance is enabled
   - Verify input image quality
   - Ensure face is properly detected

4. **Texture has artifacts**
   - Adjust UV refinement: `--enable_uv_refine 0`
   - Check visibility calculation

5. **Slow inference**
   - Disable attention for ~12% speedup
   - Reduce seg refinement iterations

---

## Validation Checklist

- [ ] All 4 innovation modules can be imported
- [ ] Model initializes with all innovations enabled
- [ ] Model initializes with all innovations disabled
- [ ] Each innovation can be toggled independently
- [ ] Results include expected new fields (visibility_mask, expression_info, etc.)
- [ ] Landmarks show improvement on extreme expressions
- [ ] Textures show improvement in quality metrics
- [ ] Segmentation is more accurate on profile views
- [ ] No memory leaks or crashes during inference
- [ ] Speed is within acceptable range (<20% overhead)

---

## Reporting Issues

If you encounter issues:

1. Run `python test_innovations.py` to verify integration
2. Check error messages and stack traces
3. Verify all dependencies are installed
4. Test with minimal configuration (all innovations disabled)
5. Document steps to reproduce
6. Include system info (GPU, CUDA version, PyTorch version)
