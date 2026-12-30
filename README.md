# Smart Iris Flower Classification System

## Overview
A Streamlit web application that predicts one of three Iris flower species from sepal and petal measurements using a K-Nearest Neighbors (KNN) classifier.

## Features
- Interactive flower measurement inputs
- Iris species prediction and class probabilities
- Accuracy, macro precision and macro recall
- Confusion matrix and classification report
- Streamlit web interface

## Run locally
1. Install Python 3.9 or later.
2. Open a terminal in this project folder.
3. (Optional) Create and activate a virtual environment.
4. Install dependencies:
   `pip install -r requirements.txt`
5. Start the app:
   `streamlit run app.py`

## Deploy on Streamlit Community Cloud
1. Create/sign in to GitHub.
2. Create a **public** repository, for example `rca-iris-classifier`.
3. Upload `app.py`, `requirements.txt`, and `README.md` to the repository root.
4. Visit https://share.streamlit.io/ and sign in with GitHub.
5. Select **Create app**, choose your repository, branch `main`, and main file `app.py`.
6. Click **Deploy**. Wait for the build to finish.
7. Open the generated URL and test a prediction and the Model Performance tab.
8. Copy the live URL into your activity submission.

## Important
The live URL is not created by this project package. You must complete the deployment steps using your GitHub account. Do not submit a made-up URL. Add your actual live URL and screenshots after testing.
