# Homework 3: Image Segmentation on BSDS500
This project implements an image segmentation pipeline using unsupervised clustering on the Berkeley Segmentation Dataset and Benchmark (BSDS500).

## Dataset
- **Name**: Berkeley Segmentation Dataset and Benchmark (BSDS500)
- **Source**: https://www2.eecs.berkeley.edu/Research/Projects/CS/vision/grouping/resources.html
- **Terms of use**: The dataset is provided for non-commercial research and educational purposes. Users should cite the original papers.
- **Setup**: Download the dataset manually from the official page and extract it. Place it in the project folder with this layout:
```bash
BSDS500/data/images/{train,val,test}/*.jpg
BSDS500/data/groundTruth/{train,val,test}/*.mat
```
The official splits are used (200 / 100 / 200 images).

## Setup
```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Environment
python 3.14
numpy 2.4.4
scipy 1.17.1
scikit-learn 1.9.1
scikit-image 0.26.0
pandas 3.0.2
matplotlib 3.10.8
opencv-python 5.0.0.93

## Reproduce the experiments
Run all commands from the project folder, in this order:
```bash
python run_experiments.py  #parameter search on validation, then test evaluation
python generate_figures.py   #generate three figure 
```
## Reproducibility
Random seed: 42 (NumPy and scikit-learn).

## Repository structure
- `dataset_utils.py`: loads images and all human annotations.
- `clustering.py`: feature extraction, clustering methods and region merging.
- `metrics.py`: mIoU, ARI and Boundary F-score.
- `run_experiments.py`: parameter selection on validation and final evaluation on test.
- `generate_figures.py`: creates comparison figures.
- `best_params.json`: selected the best K and lambda.
- `results_test.csv`: per-image test results.
- `requirements.txt`: lists the Python dependencies.
- `report_HW3.pdf`: project report.
- `images/` : figures 