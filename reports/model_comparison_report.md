# Classification Model Comparison Report

## Test Set Performance Summary

| model_key | test_accuracy | test_precision | test_recall | test_f1 | test_macro_f1 | test_roc_auc | training_time_sec | epochs_completed | inference_ms_per_image | model_size_mb |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| resnet50 | 0.986 | 0.9892 | 0.9787 | 0.984 | 0.9858 | 0.9995 | 43583.86 | 10 | 31.99 | 91.55 |
| mobilenetv2 | 0.986 | 0.9892 | 0.9787 | 0.984 | 0.9858 | 0.9981 | 3262.72 | 10 | 6.84 | 23.72 |
| efficientnetb0 | 0.9814 | 0.9787 | 0.9787 | 0.9787 | 0.9811 | 0.9983 | 2359.38 | 10 | 9.9 | 38.3 |
| custom_cnn | 0.8372 | 0.8471 | 0.766 | 0.8045 | 0.8325 | 0.8716 | 876.11 | 14 | 5.26 | 1.42 |

## Selected Best Model: `resnet50`
- **Test Accuracy:** 0.9860
- **Test Macro F1:** 0.9858
- **Test ROC-AUC:** 0.9995
- **Training Time:** 43583.86s
- **CPU Inference Latency:** 31.99 ms/image
- **Saved Artifact:** `C:\Users\DURGESH\OneDrive - galgotiasuniversity.edu.in\Desktop\Aerial Object Classification - Detection\models\best_classifier.keras`

## McNemar's Statistical Significance Test (Custom CNN vs Best Transfer Model)
- `custom_cnn` right & `resnet50` wrong: 3
- `custom_cnn` wrong & `resnet50` right: 35
- Two-sided exact p-value: `0.000000`