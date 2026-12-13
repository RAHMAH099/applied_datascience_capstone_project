# Bean Leaf Disease Detection

Applied Data Science Capstone Project, December 2026

**Group members:** Namugwanya Rahmah and Nattabi Joanitah


**Hosted app:** https://bean-leaf-doctor.streamlit.app/

**Model on Hugging Face:** https://huggingface.co/nattly/bean-leaf-mobilenetv2

**Video presentation:** 

## Problem
Smallholder bean farmers in Uganda often cannot identify leaf diseases early,
which reduces their harvest. This project classifies a photo of a bean leaf as
healthy, angular leaf spot or bean rust. The best model is deployed as a web
app that farmers and extension workers can use from a phone or a computer.

## Data
- **Source:** Beans dataset by Makerere AI Lab, on Hugging Face (AI-Lab-Makerere/beans). Original project: https://github.com/AI-Lab-Makerere/ibean/
- **Licence:** MIT, as listed in the dataset's Hugging Face metadata. The dataset card does not give further licensing details.
- **Size:** 1,034 training, 133 validation and 128 test images (500x500 JPEG), three classes: angular_leaf_spot, bean_rust, healthy.
- **Preparation:** images resized to 224x224; no images removed (no corrupt or duplicate images were found).
- **Citation:** Makerere AI Lab, "Bean disease dataset", January 2020.

## Exploratory data analysis
- Classes are almost perfectly balanced in every split (about 340 / 44 / 43 images per class).
- All 1,295 images are 500x500 pixels and opened without errors.
- Healthy leaves are the greenest; bean rust is the least green.
- Average brightness differs somewhat by class (healthy 116.8, angular leaf spot 111.9, bean rust 106.5) but overlaps heavily.
- No exact or near-duplicate images are shared between splits (rough check).

## Methods
- **Baseline:** small CNN trained from scratch (three convolution blocks, data augmentation, dropout).
- **Stronger model:** MobileNetV2 pretrained on ImageNet, trained in two phases (new classification layer, then the top 30 layers fine-tuned with a small learning rate).
- Both models were evaluated on the same 128 test images. The test set was not used for training or model selection.

## Results (test set, 128 images)
| Model | Accuracy | Macro F1 |
|---|---|---|
| Baseline CNN | 0.734 | 0.727 |
| **MobileNetV2 (fine-tuned)** | **0.945** | **0.945** |

MobileNetV2 per-class F1: angular leaf spot 0.93, bean rust 0.91, healthy 0.99.

**Errors:** MobileNetV2 made 7 mistakes out of 128. Five were bean rust predicted
as angular leaf spot (both diseases cause spots), one was angular leaf spot
predicted as bean rust, and one was bean rust predicted as healthy.


## Responsible use
- A diseased leaf predicted as healthy could lead a farmer to skip treatment; a wrong disease could lead to the wrong treatment. The app shows confidence and the second most likely class, warns when it is unsure, and advises confirming with an agricultural extension officer.
- The data comes from one source in Uganda, so the model may work less well on other varieties, cameras, lighting or regions. The dataset card gives little detail on how images were collected and labelled.

## How to run
```bash
git clone https://github.com/RAHMAH099/applied_datascience_capstone_project.git
cd applied_datascience_capstone_project
pip install -r requirements.txt
streamlit run app/app.py
```
The app downloads the trained model from Hugging Face on first start.
To retrain, run the notebooks in order startind with the EDA and the the modelling and evaluation (a GPU runtime in Google Colab is recommended for each).

## Limitations and possible improvements
- Only three classes; it cannot say "this is not a bean leaf" and always returns one of the three answers.
- Small test set (128 images), so accuracy may differ by a few points on new data.
- Improvements: add a "not a leaf" class, collect photos from more regions and phones, add more diseases, test on real farmer photos.

## Contributions
- **Namugwanya Rahmah:**
EDA notebook
Streamlit app and deployment
README

- **Nattabi Joanitah:**
Modelling and evaluation notebook (run it herself)
Upload the model to her own Hugging Face account
requirements.txt and .gitignore


## Sources and acknowledgements
- Beans dataset, Makerere AI Lab.
- MobileNetV2 architecture with ImageNet pretrained weights, via Keras / TensorFlow.
- Libraries: TensorFlow/Keras, Hugging Face datasets and hub, scikit-learn, pandas, matplotlib, Streamlit.
