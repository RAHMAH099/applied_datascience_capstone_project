# Bean Leaf Disease Detection

Applied Data Science Capstone Project, December 2026

**Group members:** Namugwanya Rahmah and Nattabi Joanitah


**Hosted app:** https://bean-leaf-doctor.streamlit.app/

**Model on Hugging Face:** https://huggingface.co/nattly/bean-leaf-mobilenetv2

**Video presentation:** https://drive.google.com/file/d/1erLuTCQncSmL9Kn0ADIGRBlj86jGZwCk/view?usp=sharing
                        https://drive.google.com/file/d/17h4KuRgu6OqJRX3TUQ27ZSF-_wy28Ito/view?usp=sharing
                        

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
The wrong predictions ranged from 49% to 98% confidence, so confidence alone
cannot be used to catch every mistake.


## The app
The Streamlit app (link at the top) lets a user upload a leaf photo or use the
phone camera. It shows the predicted class in plain words, the confidence, the
second most likely class, and simple advice. It shows a clear error for files
that are not images or are too small, and a warning when the model is not sure.
It works on a phone and a computer.


## Responsible use
- A diseased leaf predicted as healthy could lead a farmer to skip treatment,
  and the wrong disease could lead to the wrong treatment. In our test, one
  bean rust leaf was predicted as healthy with 98% confidence.
- The model's confidence is not a guarantee. Wrong predictions ranged from 49%
  to 98% confidence, so the app always advises confirming with an agricultural
  extension officer.
- The model only knows three classes. It cannot tell when a photo is not a bean
  leaf: in our own testing, a photo of a flower was labelled "healthy" with
  very high confidence. The app therefore shows a notice that it only knows
  bean leaves and that results for other photos should be ignored.
- The data comes from one source in Uganda, so the model may work less well on
  other bean varieties, cameras, lighting or regions. The dataset card gives
  little detail on how images were collected and labelled.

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
**Limitations**
- Only three classes. There is no "not a bean leaf" class, so photos of flowers,
  other plants or objects still get one of the three answers, often with high
  confidence. A confidence threshold does not fix this.
- Small test set (128 images), so accuracy may differ by a few points on new data.
- Training photos come from one source, so results on other phones, fields and
  varieties are untested.
- Bean rust and angular leaf spot are the most confused pair.

**Possible improvements**
- Add a fourth class, "not a bean leaf", trained on photos of flowers, other
  plants, hands, soil and objects.
- Collect photos from more regions and phones, and test on real farmer photos.
- Add more diseases and pests.

## Contributions
- **Namugwanya Rahmah:**
EDA notebook
Streamlit app and deployment
README

- **Nattabi Joanitah:**
Modelling and evaluation notebook 
Upload the model to Hugging Face account
requirements.txt and .gitignore


## Sources and acknowledgements
- Beans dataset, Makerere AI Lab.
- MobileNetV2 architecture with ImageNet pretrained weights, via Keras / TensorFlow.
- Libraries: TensorFlow/Keras, Hugging Face datasets and hub, scikit-learn, pandas, matplotlib, Streamlit.
