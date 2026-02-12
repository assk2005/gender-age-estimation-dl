# Gender and Age Estimation using Deep Learning

A deep learning project that predicts a person's **gender** and **age**
from facial images using a Convolutional Neural Network (CNN).\
The system supports both **image-based prediction** and **real-time
webcam detection**.

------------------------------------------------------------------------

## Project Overview

This project uses a multi-output CNN model trained on the **UTKFace
dataset** to perform:

-   **Gender classification** (Male / Female)
-   **Age estimation** (regression)

The trained model is integrated with an OpenCV-based interface to enable
real-time predictions from webcam or image input.

------------------------------------------------------------------------

## Features

-   Multi-output CNN architecture
-   Gender classification using sigmoid activation
-   Age estimation using regression
-   Real-time webcam detection
-   Image-based prediction
-   Pretrained model included

------------------------------------------------------------------------

## Dataset

**UTKFace Dataset**

The dataset contains facial images labeled with: - Age - Gender - Race

Filename format:

    age_gender_race_timestamp.jpg
    Example:
    25_1_0_20170116174525125.jpg

Download dataset: https://susanqq.github.io/UTKFace/

After downloading, place it in:

    Dataset/UTKFace/

------------------------------------------------------------------------

## Model Architecture

Input:

    128 × 128 × 1 (grayscale image)

CNN Structure:

    Conv2D(32) → MaxPool
    Conv2D(64) → MaxPool
    Conv2D(128) → MaxPool
    Conv2D(256) → MaxPool
    Flatten
    Dense(256) → Dropout
    Dense(256) → Dropout

Outputs: - Gender: Binary classification (sigmoid) - Age: Regression
output (ReLU)

------------------------------------------------------------------------

## Project Structure

    Gender-Age-Estimation/
    │
    ├── main/
    │   ├── model_train.py
    │   └── interface.py
    │
    ├── gender_age_detection_model.h5
    ├── requirements.txt
    ├── README.md
    └── Dataset/
        └── UTKFace/

------------------------------------------------------------------------

## Installation

### 1. Clone the repository

    git clone https://github.com/YOUR_USERNAME/gender-age-estimation-dl.git
    cd gender-age-estimation-dl

### 2. Install dependencies

    pip install -r requirements.txt

------------------------------------------------------------------------

## Usage

### Run prediction interface

    python main/interface.py

This will: - Open webcam - Detect face - Predict age and gender -
Display results in real time

------------------------------------------------------------------------

### Train the model

    python main/model_train.py

This will: - Load dataset - Train CNN - Save model as `.h5` file

------------------------------------------------------------------------

## Output Example

    Gender: Female
    Age: 24

------------------------------------------------------------------------

## Technologies Used

-   Python
-   TensorFlow / Keras
-   OpenCV
-   NumPy
-   Pandas
-   Matplotlib

------------------------------------------------------------------------

## Future Improvements

-   Add face detection before prediction
-   Use pretrained models (MobileNet, ResNet)
-   Improve age estimation accuracy
-   Deploy as a web application
-   Add GUI interface

------------------------------------------------------------------------

## Author

**ASSK**\
B.Tech CSE (AI & ML)\
Graphic Era University

------------------------------------------------------------------------

## License

This project is for academic and educational purposes.
