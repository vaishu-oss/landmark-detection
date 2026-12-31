# 🏛️ Landmark-Detection

Scene-Scout is a landmark recognition project that identifies landmarks in photos using **VGG19** in TensorFlow/Keras.

---

## 📁 Project Structure

```
Scene-Scout/
├── README.md
├── requirements.txt              # Python dependencies
├── Landmark_2000_VGG19.ipynb     # Main notebook
├── train.csv                     # Your source file (add locally)
├── train_2000.csv                # Created by the notebook
└── <image folders>/              # Your local JPG images
```

## 🔹 File Descriptions

| File | Purpose |
|------|---------|
| `Landmark_2000_VGG19.ipynb` | Creates the 2000-row subset and runs the VGG19 workflow |
| `train.csv` | Source file with image IDs and labels |
| `train_2000.csv` | 2000-row subset generated from `train.csv` |
| `requirements.txt` | Lists the required libraries |

---

## ⚠️ Important

- This project generates `train_2000.csv` from your own `train.csv` and local JPG images.
- The actual 2000-row CSV cannot be generated without the source `train.csv` and local image-ID mapping.
- Open `Landmark_2000_VGG19.ipynb` in the same folder as your `train.csv` and image folders, then run the cells.
- The notebook will create `train_2000.csv` automatically.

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
pandas
numpy
pillow
jupyter
```

---

## ⚙️ How to Run Locally

1. Place `train.csv` and your image folders next to the notebook.
2. Start Jupyter:

```bash
jupyter notebook Landmark_2000_VGG19.ipynb
```

3. Run all cells in order.

---

## 💡 Features

- Automatic creation of a 2000-row training subset
- Landmark classification with VGG19
- Notebook-based workflow

## 🚧 Future Scope

- Training on more images and landmarks
- Web interface for photo uploads

---

## 🧠 Authors

Vaishnavi, Malya and Kopal

