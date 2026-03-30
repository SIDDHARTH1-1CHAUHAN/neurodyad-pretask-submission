# NeuroDyads Pre-task Submission

Prepared by Siddharth Chauhan  
Submission for ML4SCI GSoC 2026 - NeuroDyads pre-task

This repository contains my test task materials and results for the NeuroDyads pre-task.

## Contents

- `neurodyad_pretask.ipynb`: my executed notebook containing the full workflow and outputs.
- `neurodyad_pretask.py`: script version of my analysis pipeline.
- `figures/`: key figures from preprocessing, embedding, and control analysis.
- `metrics/`: final metrics and summary text from my executed run.

## What I did

- I segmented the data using `DIN1` markers.
- I aligned Listener and Speaker by shared overlap within the positive and negative segments.
- I dropped `EEG VREF` before downstream processing.
- I fitted ICA separately for each participant.
- I built a joint `T x 128` matrix from the paired EEG channels.
- I applied per-channel z-normalization.
- I learned a 3D CEBRA embedding.
- I ran a shuffled-label control for comparison.

## Main result

- My final matrix shape was `(75375, 128)`.
- My main KNN accuracy was `1.0`.
- My main goodness-of-fit was `0.8170099862168134`.
- My shuffled KNN accuracy was `0.5045439469320067`.
- My shuffled goodness-of-fit was `-1.125419483225053e-06`.

## Important note

I fitted ICA separately for Listener and Speaker, and no components were excluded in the final executed run. I therefore interpret the PSD comparison as a pipeline sanity check rather than finalized artifact cleaning.

## Limitation

The biggest limitation in my current setup is the sample-wise train/test split on temporally adjacent EEG samples. Blocked or segment-level validation would be a better follow-up.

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
