# 🏞️ Scene-Scout

Scene-Scout is a landscape detection app that identifies the type of scenery in a photo, such as a **mountain, forest, sea or desert**. It uses transfer learning with **MobileNetV2** in TensorFlow/Keras.

---

## 📁 Project Structure

```
Scene-Scout/
├── .gitignore
├── README.md
├── requirements.txt        # Python dependencies
├── app.py                  # Web interface (entry point)
├── src/
│   ├── train.py            # Train the model
│   ├── predict.py          # Classify a single image
│   └── preprocess.py       # Load and augment images
├── models/                 # Saved model (gitignored)
└── data/                   # Dataset (gitignored)
    ├── train/              # mountain/ forest/ sea/ desert/
    └── val/                # mountain/ forest/ sea/ desert/
```

## 🔹 File Descriptions

| File | Purpose |
|------|---------|
| `app.py` | Streamlit app to upload a photo and see the prediction |
| `src/train.py` | Trains and saves the classifier |
| `src/predict.py` | Predicts the landscape type of one image |
| `src/preprocess.py` | Resizes, normalizes and augments images |
| `requirements.txt` | Lists the required libraries |

---

## 🔧 Setup

```bash
git clone https://github.com/YOUR_USERNAME/Scene-Scout
cd Scene-Scout
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

`requirements.txt`:

```
tensorflow
numpy
pillow
streamlit
```

---

## ⚙️ How to Run Locally

**Train the model**

```bash
python src/train.py --data data --epochs 10
```

**Classify an image**

```bash
python src/predict.py --image path/to/landscape.jpg
```

**Run the web app**

```bash
streamlit run app.py
```

🧩 **Note:** Add your dataset to `data/` and train the model before predicting.

---

## 💡 Features

- Classification of four landscape types
- Confidence score for each prediction
- Transfer learning with MobileNetV2
- Image augmentation
- Simple upload-and-predict interface

## 🚧 Future Scope

- More landscape categories
- Multiple labels for mixed scenes
- Mobile app version

---

## 🧠 Authors

Vaishnavi, Malya and Kopal


