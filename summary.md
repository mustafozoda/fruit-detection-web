# Fruit Detection with YOLO Models

## Objective

This project evaluates three object detection pipelines for fruit classification (Apple, Banana, Grape, Orange, Pineapple, Watermelon):

1. **YOLOv8s** trained on the full imbalanced dataset (7108 training images).
2. **YOLO11m** trained on the same full dataset.
3. **YOLO11m** trained on a **balanced and reduced** dataset (2491 training images, balanced to ~1372 instances per class).

The goal was to compare model architectures and assess the impact of dataset balancing and size reduction on detection performance.

---

## Dataset

- **Full dataset**: 7108 train, 914 validation, 457 test images.
- **Balanced dataset**: 2491 train images (same validation/test).  
  Class distribution was equalized to the original minimum (Pineapple: 1372 instances) using a greedy selection algorithm.

---

## Key Results

### Overall Performance (Test Set)

| Model              | mAP50  | mAP50‑95 | Precision | Recall |
| ------------------ | ------ | -------- | --------- | ------ |
| YOLOv8s (full)     | 0.4449 | 0.2884   | 0.5400    | 0.4241 |
| YOLO11m (full)     | 0.4701 | 0.3094   | 0.5667    | 0.4594 |
| YOLO11m (balanced) | 0.4512 | 0.2972   | 0.5245    | 0.4253 |

- **YOLO11m on the full dataset** achieves the best overall test mAP50 (0.4701) and mAP50‑95 (0.3094), outperforming YOLOv8s by ~2.5% mAP50.
- The balanced model, despite using only **35% of the training data**, performs comparably to YOLOv8s (mAP50 0.4512 vs. 0.4449), showing that a well‑balanced smaller dataset can rival a larger imbalanced one with a weaker architecture.
- However, the balanced model falls short of YOLO11m on full data, indicating that the extra data still provides a performance advantage even when imbalanced.

### Per‑Class Validation mAP50

| Class      | YOLOv8s (full) | YOLO11m (full) | YOLO11m (balanced) |
| ---------- | -------------- | -------------- | ------------------ |
| Apple      | 0.3546         | 0.4164         | 0.3337             |
| Banana     | 0.3088         | 0.3667         | 0.2975             |
| Grape      | 0.2795         | 0.2975         | 0.2641             |
| Orange     | 0.2690         | 0.2772         | 0.2879             |
| Pineapple  | 0.3528         | 0.4117         | 0.3898             |
| Watermelon | 0.4614         | 0.4976         | 0.4783             |

- YOLO11m on full data consistently outperforms YOLOv8s on most classes, especially on minority classes (Pineapple, Watermelon).
- The balanced model slightly improves detection of **Orange** (the largest class in the original set) but shows lower scores for other classes compared to the full YOLO11m.  
  This suggests that dataset reduction (even with balancing) may hurt performance on some categories, possibly due to loss of diversity.

---

## Conclusions

- **YOLO11m** is a stronger backbone than YOLOv8s for this fruit detection task, providing consistent gains across all metrics.
- Using a **balanced subset** reduces the training set to ~35% of its original size while maintaining performance close to the full YOLOv8s baseline. This demonstrates that strategic data reduction can be efficient for rapid experimentation or resource‑constrained scenarios.
- For maximum accuracy, the **full imbalanced dataset with YOLO11m** remains the best choice. The balanced dataset does not surpass the full dataset’s performance, indicating that the extra data (even if imbalanced) still contributes valuable information.

---

## Visual Highlights

- **Dataset splits**: All experiments used the same validation/test sets (914/457 images).
- **Training curves**: YOLO11m converges faster and achieves lower loss than YOLOv8s.
- **Class distribution**: The balanced dataset successfully equalized instance counts, though this did not translate into superior per‑class accuracy compared to the full model.

---

_Full comparison plots, metrics, and per‑class performance are available in the generated reports._
