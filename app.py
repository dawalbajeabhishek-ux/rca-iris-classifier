import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

st.set_page_config(page_title="Smart Iris Classifier", page_icon="🌸", layout="wide")

@st.cache_resource
def train_model():
    iris = load_iris(as_frame=True)
    X, y = iris.data, iris.target
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    model = Pipeline([
        ("scaler", StandardScaler()),
        ("knn", KNeighborsClassifier(n_neighbors=5))
    ])
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    return iris, model, X_test, y_test, predictions

iris, model, X_test, y_test, predictions = train_model()
names = list(iris.target_names)
accuracy = accuracy_score(y_test, predictions)

st.title("🌸 Smart Iris Flower Classification")
st.write("Predict an Iris flower species using a K-Nearest Neighbors (KNN) machine learning model.")
st.divider()

tab1, tab2, tab3 = st.tabs(["Make a Prediction", "Model Performance", "About the Project"])

with tab1:
    st.subheader("Enter flower measurements")
    c1, c2 = st.columns(2)
    with c1:
        sepal_length = st.number_input("Sepal length (cm)", 4.0, 8.0, 5.1, 0.1)
        sepal_width = st.number_input("Sepal width (cm)", 2.0, 4.5, 3.5, 0.1)
    with c2:
        petal_length = st.number_input("Petal length (cm)", 1.0, 7.0, 1.4, 0.1)
        petal_width = st.number_input("Petal width (cm)", 0.1, 2.5, 0.2, 0.1)

    if st.button("Predict Iris Species", type="primary"):
        sample = pd.DataFrame(
            [[sepal_length, sepal_width, petal_length, petal_width]],
            columns=iris.feature_names
        )
        predicted = int(model.predict(sample)[0])
        probabilities = model.predict_proba(sample)[0]
        st.success(f"Predicted species: {names[predicted].title()}")
        st.write("Prediction confidence (model probability):")
        for name, probability in zip(names, probabilities):
            st.write(f"**{name.title()}** — {probability:.1%}")
            st.progress(float(probability))

with tab2:
    st.subheader("Evaluation on the test dataset")
    a, b, c = st.columns(3)
    report = classification_report(y_test, predictions, target_names=names, output_dict=True)
    a.metric("Accuracy", f"{accuracy:.2%}")
    b.metric("Macro precision", f"{report['macro avg']['precision']:.2%}")
    c.metric("Macro recall", f"{report['macro avg']['recall']:.2%}")

    cm = confusion_matrix(y_test, predictions)
    fig, ax = plt.subplots()
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=names, yticklabels=names, ax=ax)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("Actual label")
    ax.set_title("Confusion Matrix")
    st.pyplot(fig)
    plt.close(fig)

    st.write("**Classification report**")
    st.dataframe(pd.DataFrame(report).T.round(3), use_container_width=True)

with tab3:
    st.subheader("Project details")
    st.markdown("""
    **Problem:** Identify the species of an Iris flower from its physical measurements.

    **Dataset:** The built-in Iris dataset from Scikit-learn. It contains 150 samples,
    four numerical features and three species: Setosa, Versicolor and Virginica.

    **Algorithm:** K-Nearest Neighbors (KNN), with K = 5.

    **Workflow:**
    1. Load the Iris dataset.
    2. Split the data into 80% training and 20% testing sets.
    3. Standardize features using StandardScaler.
    4. Train the KNN classifier.
    5. Evaluate predictions using accuracy, precision, recall, F1-score and confusion matrix.
    6. Accept user measurements and predict the flower species.

    **Note:** This is an educational machine learning demonstration, not a botanical or scientific diagnostic tool.
    """)
    st.info("Developed for the RCA CIE Activity-6: Project Deployment.")
