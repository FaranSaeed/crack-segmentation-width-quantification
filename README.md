# Crack Segmentation & Width Quantification for Structural Health Monitoring

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)

> 🏆 **Best Paper, Technical Session III (AI, Digital Technologies & Renewable Energy)** and **Author Award** at ICCRIDM-2026, UET Peshawar.
> Journal version forthcoming in the *International Journal of Innovations in Science & Technology (IJIST)*.

Code for the paper **"Deep Learning-Based Crack Segmentation and Width Quantification for Structural Health Monitoring"**.

The model segments cracks in structural surface images, then converts pixel measurements into **real-world crack widths in millimetres**.

<!-- [ADD] a hero image: input | predicted mask | width map -->
<!-- ![Demo](results/demo.png) -->

---

## Results

| Metric | Score |
|---|---|
| IoU       | **0.616** |
| Dice      | **0.761** |
| Precision | 0.761 |
| Recall    | 0.765 |

Measured on a held-out 10% split (310 images, `random_state=42`), at a 0.5 threshold, averaged over batches. The same split was used to pick the best checkpoint (lowest validation loss over 15 epochs), so treat it as a validation score rather than a fully independent test.

Training: U-Net + ResNet34 (ImageNet weights), 256×256 inputs, Dice + BCE loss, Adam (lr 1e-4), batch size 16, Colab Tesla T4.

These scores beat the baseline of the source repository ([khanhha/crack_segmentation](https://github.com/khanhha/crack_segmentation)). <!-- [ADD] baseline IoU / Dice for comparison -->

### Key finding
**Annotation inconsistency across sub-datasets, not model capacity, was the bottleneck.**
Swapping to an EfficientNet-B3 encoder and training at a higher resolution gave negligible gains. Cleaning the data mattered more than a bigger model.

---

## Method

1. **Segmentation:** U-Net with a ResNet34 encoder (`segmentation-models-pytorch`).
2. **Skeletonization:** the predicted mask is thinned to a 1-pixel centreline (`skimage`).
3. **Width estimation:** a distance transform (`scipy`) gives the distance from each centreline pixel to the crack edge, which is converted to a pixel width.
4. **Pixel → mm:** width (px) = 2 × distance-to-edge at each skeleton pixel, then divided by a **pixels-per-mm calibration value** the user enters in the app (default 4.0). The mm results are only as accurate as this calibration.
5. **App:** a Streamlit interface to upload an image and get the mask and width measurements.

---

## Data

The dataset is **not included** in this repo. Download it from the source:

- **Merged dataset:** 11,298 images from 12 sub-datasets ([khanhha/crack_segmentation](https://github.com/khanhha/crack_segmentation))
- **Run in this repo (the results above):** 3,098 images with matching masks → 2,788 train / 310 validation
- **Separate curation run:** a cleaned subset of 5,176 image-mask pairs from Rissbilder, DeepCrack, GAPS, CFD and CrackTree, used to study annotation consistency <!-- [ADD] its results / notebook if you want to include it -->

The notebook expects the data in Google Drive as `Cracks_images_data/images.zip` and `masks.zip`. Change `DATASET_DIR` in the notebook if yours is elsewhere.

---

## Repository structure

```
crack-segmentation-width-quantification/
├── notebooks/
│   └── crack_segmentation.ipynb   # data checks, training, evaluation, width measurement (Colab)
├── src/
│   └── app.py                     # Streamlit app
├── weights/                       # put best_crack_model.pth here (not in git)
├── results/                       # plots and sample predictions
├── requirements.txt
├── LICENSE
└── README.md
```

---

## How to run

```bash
# 1. Clone
git clone https://github.com/FaranSaeed/crack-segmentation-width-quantification.git
cd crack-segmentation-width-quantification

# 2. Install dependencies
pip install -r requirements.txt

# 3. Download the model weights (93 MB)
#    Get best_crack_model.pth from the Releases page:
#    https://github.com/FaranSaeed/crack-segmentation-width-quantification/releases
#    and save it as weights/best_crack_model.pth

# 4. Launch the app
streamlit run src/app.py
```

**Training:** open `notebooks/crack_segmentation.ipynb` in Google Colab (GPU runtime) and run the cells in order.

---

## Screenshots

<!-- [ADD] put images in results/ and uncomment -->
<!-- ![Streamlit app](results/app.png) -->
<!-- ![Sample predictions](results/predictions.png) -->

---

## Authors

- **Faran Saeed**
- **Ayesha Nageen**
- **Jawaria Javed**
- **Syed Misbah Un Noor** (guide)

<!-- [ADD] exact author order as in the paper -->

## Citation

```bibtex
@inproceedings{crackseg_iccridm2026,
  title     = {Deep Learning-Based Crack Segmentation and Width Quantification for Structural Health Monitoring},
  author    = {[ADD author list in paper order]},
  booktitle = {ICCRIDM-2026},
  address   = {UET Peshawar, Pakistan},
  year      = {2026}
}
```

## License

MIT. See [LICENSE](LICENSE).
