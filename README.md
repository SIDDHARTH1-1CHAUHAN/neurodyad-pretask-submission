# NeuroDyads Pre-task Submission

Prepared by Siddharth Chauhan  
Submission for ML4SCI GSoC 2026 - NeuroDyads pre-task

This repository contains Siddharth Chauhan's test task materials and results for the NeuroDyads pre-task.

## Contents

- `neurodyad_pretask.ipynb`: executed notebook containing the full workflow and outputs.
- `neurodyad_pretask.py`: script version of the analysis pipeline.
- `figures/`: key figures from preprocessing, embedding, and control analysis.
- `metrics/`: final metrics and summary text from the executed run.

## What I did

- Segmented the data using `DIN1` markers.
- Aligned Listener and Speaker by shared overlap within the positive and negative segments.
- Dropped `EEG VREF` before downstream processing.
- Fitted ICA separately for each participant.
- Built a joint `T x 128` matrix from the paired EEG channels.
- Applied per-channel z-normalization.
- Learned a 3D CEBRA embedding.
- Ran a shuffled-label control for comparison.

## Main result

- Matrix shape: `(75375, 128)`
- Main KNN accuracy: `1.0`
- Main goodness-of-fit: `0.8170099862168134`
- Shuffled KNN accuracy: `0.5045439469320067`
- Shuffled goodness-of-fit: `-1.125419483225053e-06`

## Important note

ICA was fitted separately for Listener and Speaker, and no components were excluded in the final executed run. The PSD comparison should therefore be interpreted as a pipeline sanity check rather than finalized artifact cleaning.

## Limitation

The biggest limitation is the sample-wise train/test split on temporally adjacent EEG samples. Blocked or segment-level validation would be a better follow-up.

## Files to review first

- `neurodyad_pretask.ipynb`
- `figures/listener_psd_before_after_ica.png`
- `figures/embedding_main_3d.png`
- `figures/embedding_shuffled_3d.png`
- `metrics/metrics.json`

## Key figures

![Listener PSD before and after ICA](figures/listener_psd_before_after_ica.png)

![Main 3D CEBRA embedding](figures/embedding_main_3d.png)

![Shuffled-label 3D CEBRA embedding](figures/embedding_shuffled_3d.png)
