# Local-Trigger Backdoor Defense: Median Filtering and Morphological Opening

A comparative study of lightweight input preprocessing defenses against local-trigger backdoor attacks on MNIST handwritten digit classifiers.

## Overview

This project implements and compares **two classical image processing defenses** against backdoor attacks where adversaries embed small local triggers (2×2 pixel patterns) into training images:

1. **3×3 Median Filtering**: Replaces each pixel with the median of its 3×3 neighborhood
2. **Morphological Opening**: Erosion followed by dilation to remove small bright artifacts

Both methods sanitize poisoned training data before model training, eliminating trigger patterns while preserving digit structure.

## Threat Model

**Attack**: Local-trigger backdoor on MNIST classification
- **Trigger type**: 2×2 white square pattern (value 1.0) at bottom-right corner
- **Target label**: 0 (model misclassifies triggered samples as "0")
- **Poison rate**: 5% of training data (maximum allowed)
- **Stealth**: High clean accuracy maintained on benign inputs

**Defense Goal**:
- Remove trigger patterns from training data
- Maintain high accuracy on clean samples
- No model modification or access to model internals required