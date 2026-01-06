# Smart Vision Analyzer

## 📌 Project Overview

Smart Vision Analyzer is a **Deep Learning based Image Captioning and Human Action Recognition system**. The system uses **CNN + LSTM architectures** to analyze an input image, generate a meaningful caption, and recognize the human action present in the image. The application is integrated with a **REST API backend** and a **web-based frontend** for user interaction.

This project is developed as part of academic coursework to demonstrate practical understanding of:

* Convolutional Neural Networks (CNN)
* Long Short-Term Memory (LSTM)
* Image Captioning
* Action Recognition
* REST API based ML deployment

---

## 🎯 Objectives

* Extract visual features from images using CNN
* Generate natural language captions using LSTM
* Recognize human actions from images
* Integrate ML models with frontend using REST API
* Provide a complete end-to-end working application

---

## 🧠 System Architecture

1. **Frontend (HTML/CSS/JavaScript)**

   * Image upload interface
   * Displays caption and detected action
   * Communicates with backend via REST API

2. **Backend (Python + Flask/FastAPI)**

   * Receives image from frontend
   * Processes image using CNN
   * Generates caption using LSTM
   * Predicts action using trained model
   * Sends results back as JSON

3. **Models**

   * CNN for feature extraction
   * LSTM for caption generation
   * CNN-based classifier for action recognition

---

## 🗂️ Project Structure

```
image-caption-action-recognition/
│── backend/
│   ├── app.py
│   ├── model_loader.py
│   ├── requirements.txt
│   └── models/
│       ├── caption_model.h5
│       └── action_model.h5
│
│── frontend/
│   └── index.html
│
│── sample_images/
│   ├── image 1.png
│   ├── web page.png
│
│── README.md
```

---

## ⚙️ Installation & Setup

### 1️⃣ Clone Repository

```bash
git clone https://github.com/abdul_mueed22/smart-vision-analyzer.git
cd smart-vision-analyzer
```

### 2️⃣ Create Virtual Environment

```bash
python -m venv venv
venv\Scripts\activate   # Windows
```

### 3️⃣ Install Dependencies

```bash
pip install -r requirements.txt
```

### 4️⃣ Run Backend Server

```bash
python main.py
```

Server will start at:

```
http://localhost:5000
```

### 5️⃣ Run Frontend

Open `index.html` in a browser or use VS Code Live Server.

---

## 🔁 API Endpoints

### 📌 Generate Caption

**POST** `/caption`

### 📌 Recognize Action

**POST** `/action`

Both endpoints accept an image file and return JSON responses.

---

## 🖼️ Sample Output

* **Caption:** A person riding a bicycle on the road
* **Action:** Cycling
* **Confidence:** 0.92

Sample images are provided in the `sample_images` folder.

---

## 📚 Dataset

Publicly available datasets were used for training, such as:

* MS COCO (Image Captioning)
* Human Action Recognition datasets

---

## 🧪 Technologies Used

* Python
* TensorFlow / Keras
* OpenCV
* Flask / FastAPI
* HTML, CSS, JavaScript

---

## 🎓 Academic Use

This project is intended for **educational purposes only** and demonstrates the practical application of deep learning concepts covered in coursework.

---

## 👤 Author

**Abdul Mueed**

---

## ✅ License

This project is open for academic learning and experimentation.
