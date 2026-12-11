# Multi-modal Drone Detection Using Integrated Computer Vision and Neural Networks
**ECE5831 Final Project**

**Description**: The increasing use of unmanned aerial vehicles (UAVs) has raised concerns about airspace security and the need for reliable drone detection systems. Detecting small drones is challenging because they appear as only a few pixels at long distances, resemble birds, and each sensor has limitations. This project investigates whether combining visible video, thermal infrared (IR) video, and audio can improve drone detection compared with using a single sensor. Using a public multi-sensor drone dataset, I fine-tune YOLO11s detectors for both cameras and evaluate three audio classifiers using log-Mel spectrograms: a small CNN trained from scratch and two versions of the pretrained PANNs CNN14. I then combine all three modalities using late fusion. The camera detectors match the published YOLOv2 baseline (F1 of 0.762 for IR and 0.761 for visible video) and perform better on distant targets, with IR F1 increasing from 0.618 to 0.774. For audio, a frozen PANNs model with a logistic-regression head achieves an F1 of 0.975, outperforming the baseline of 0.932. Finally, combining all three sensors increases clip-level macro-F1 from 0.915 for the best individual camera to 0.995, detects every drone in the test set, and reduces most false alarms produced by the visible camera alone.

## Dataset

- Dataset Repo: https://github.com/amelia-ng/drone-detection-fusion, or it can also be found in this Google Drive: https://drive.google.com/file/d/1W907uNCzhKMg-dBHW5UHYSh8iQcGqjDg/view?usp=sharing.
- Dataset Paper: "Svanström F, Alonso-Fernandez F and Englund C. (2021). A Dataset for Multi-Sensor Drone Detection", https://www.sciencedirect.com/science/article/pii/S2352340921007976#!

## Report and Slides

- Report: https://drive.google.com/file/d/1dvpLiIwT1MRAMrkDy4dsz9PFYsIJkl-_/view?usp=sharing
- Slides: https://docs.google.com/presentation/d/1ZZECCRJVZ3BMz0WCNJ1iY3ZsRFsJCvGQ/edit?usp=drive_link&ouid=113925491924111123658&rtpof=true&sd=true (download as .pptx for the best visualization).

## .IPYNB Files

To facilitate reproducibility, I have 3 .ipynb files for each sections of the project.

- 1-eda.ipynb: Data assessment and EDA.
- 2-nn-models.ipynb: NN model training and evaluation full pipeline (trained using Kaggle's free GPU).
- 3-fusion.ipynb: Fusion deploy and evaluation

## Google Drive folder
Google Drive: https://drive.google.com/drive/folders/1BhhhJcrzFiinzxFshIhrat6Oum5dEJ-9?usp=sharing
