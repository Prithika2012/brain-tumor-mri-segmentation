# Brain Tumor MRI Segmentation using U-Net

<a href="https://neuroscan-mri-prithika2012.streamlit.app/"><img src="https://img.shields.io/badge/Live%20Demo-Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" alt="Live Demo"></a>
<a href="https://colab.research.google.com/github/Prithika2012/brain-tumor-mri-segmentation/blob/main/notebooks/train_and_export_unet.ipynb"><img src="https://img.shields.io/badge/Open%20in-Colab-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=white" alt="Open In Colab"></a>
<a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.11-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python"></a>
<a href="https://www.tensorflow.org/"><img src="https://img.shields.io/badge/TensorFlow-Keras-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white" alt="TensorFlow"></a>
<a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-2EA44F?style=for-the-badge" alt="License: MIT"></a>

Pixel-level brain tumor segmentation from multi-channel FLAIR MRI slices using a 4-stage **U-Net** architecture trained with **BCE + Dice Loss** and strict **patient-level** train/validation/test splitting.

> **Try it in your browser:** Open the [Live Streamlit Demo](https://neuroscan-mri-prithika2012.streamlit.app/) to upload a brain MRI slice (or pick a built-in sample), adjust the segmentation threshold, and inspect the predicted tumor mask and area percentage.

## Key Engineering Highlights

- **Pixel-Level Localization (U-Net):** Outputs a dense spatial tumor mask rather than a single image-level label, enabling automated tumor area estimation (`%` of slice).
- **Zero Patient Leakage:** Data splitting is performed strictly at the **patient folder level** so slices from the same patient never appear in both training and test sets.
- **Imbalance-Aware Loss:** Combines Binary Cross-Entropy with **Dice Loss** so small tumor regions are accurately segmented against background brain tissue.
- **Lightweight Deployment:** Inference-only `.keras` export (~8 MB) runs smoothly on CPU in Streamlit Community Cloud.

## Quickstart (Run Locally)

```bash
git clone [https://github.com/Prithika2012/brain-tumor-mri-segmentation.git](https://github.com/Prithika2012/brain-tumor-mri-segmentation.git)
cd brain-tumor-mri-segmentation
pip install -r requirements.txt
streamlit run app.py
```

### Train from Scratch

Download the [LGG MRI Segmentation Dataset](https://www.kaggle.com/datasets/mateuszbuda/lgg-mri-segmentation) from Kaggle (Buda et al., 2019) or click **Open in Colab** above, then run:

```bash
pip install -r requirements-train.txt
python src/train.py --data_dir /path/to/kaggle_3m --epochs 25
```

## Clinical Disclaimer

This project is an academic research prototype and has not undergone clinical validation or regulatory approval. It must **not** be used for medical diagnosis.

## Author

**Prithika M** — B.E. Biomedical Engineering, Easwari Engineering College, Chennai  
GitHub: [@Prithika2012](https://github.com/Prithika2012)
