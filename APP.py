
from pathlib import Path

import streamlit as st
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="HelpDesk AI",
    page_icon="🤖",
    layout="centered"
)


# --------------------------------------------------
# TITLE AND INTRODUCTION
# --------------------------------------------------

st.title("🤖 HelpDesk AI")

st.write(
    """
    HelpDesk AI is a beginner-friendly AI application that
    automatically categorizes fictional customer support requests.

    Enter a support request below, and the machine learning model
    will predict whether it belongs to Technology, Billing,
    or Account Access.
    """
)

st.divider()


# --------------------------------------------------
# LOAD DATASET
# --------------------------------------------------

DATA_FILE = Path(__file__).parent / "tickets.csv"


@st.cache_data
def load_data(csv_contents):

    from io import StringIO

    df = pd.read_csv(StringIO(csv_contents))

    # Check required columns
    required_columns = {"request", "category"}

    if not required_columns.issubset(df.columns):
        raise ValueError(
            "Your CSV must contain the columns "
            "'request' and 'category'."
        )

    # Keep only the required columns
    df = df[["request", "category"]].copy()

    # Check for missing values
    if df.isnull().any().any():
        raise ValueError(
            "Your dataset contains missing values. "
            "Please check tickets.csv."
        )

    # Check for blank values
    if (
        df["request"].astype(str).str.strip().eq("").any()
        or df["category"].astype(str).str.strip().eq("").any()
    ):
        raise ValueError(
            "Your dataset contains blank values. "
            "Please fill in all requests and categories."
        )

    # Check total number of requests
    if len(df) != 90:
        raise ValueError(
            "The dataset must contain exactly 90 requests."
        )

    # Check category counts
    expected_counts = {
        "Technology": 30,
        "Billing": 30,
        "Account Access": 30
    }

    actual_counts = df["category"].value_counts().to_dict()

    if actual_counts != expected_counts:
        raise ValueError(
            "Each category must contain exactly 30 requests: "
            "Technology, Billing, and Account Access."
        )

    return df


# --------------------------------------------------
# TRAIN AND EVALUATE MODEL
# --------------------------------------------------

@st.cache_resource
def train_model(csv_contents):

    from io import StringIO

    df = load_data(csv_contents)

    # Separate input requests and target categories
    X = df["request"]
    y = df["category"]

    # Split into training and testing data
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    # Create machine learning pipeline
    model = Pipeline([
        (
            "tfidf",
            TfidfVectorizer()
        ),
        (
            "classifier",
            LogisticRegression(
                max_iter=1000,
                random_state=42
            )
        )
    ])

    # Train using training data only
    model.fit(X_train, y_train)

    # Evaluate using testing data
    predictions = model.predict(X_test)

    accuracy = accuracy_score(
        y_test,
        predictions
    )

    return model, accuracy, len(X_test), len(X_train)


# --------------------------------------------------
# CHECK CSV FILE AND TRAIN MODEL
# --------------------------------------------------

if not DATA_FILE.exists():

    st.error(
        "We couldn't find tickets.csv. "
        "Please place tickets.csv in the same folder as app.py."
    )

    st.stop()


try:

    csv_contents = DATA_FILE.read_text(encoding="utf-8")

    df = load_data(csv_contents)

    model, accuracy, test_count, train_count = train_model(
        csv_contents
    )

except Exception as error:

    st.error(
        f"Unable to load or train the AI model: {error}"
    )

    st.stop()


# --------------------------------------------------
# DATASET INFORMATION
# --------------------------------------------------

st.header("📊 Model Information")

st.write("### Dataset Category Counts")

category_counts = (
    df["category"]
    .value_counts()
    .reindex([
        "Technology",
        "Billing",
        "Account Access"
    ])
)

st.bar_chart(category_counts)

col1, col2, col3 = st.columns(3)

with col1:
    st.metric(
        "Total Requests",
        len(df)
    )

with col2:
    st.metric(
        "Training Examples",
        train_count
    )

with col3:
    st.metric(
        "Test Examples",
        test_count
    )

st.write("### Model Test Accuracy")

st.metric(
    "Test Accuracy",
    f"{accuracy * 100:.2f}%"
)

st.caption(
    """
    Accuracy measures how often the model correctly categorized
    the fictional test examples. It does not measure how confident
    the model is about an individual prediction.
    """
)

st.divider()


# --------------------------------------------------
# REQUEST CLASSIFICATION INTERFACE
# --------------------------------------------------

st.header("🔎 Classify a Support Request")

st.write(
    "Enter a customer support request below to see "
    "which category the AI predicts."
)

user_request = st.text_area(
    "Enter your support request:",
    height=180,
    placeholder=(
        "Example: My computer keeps freezing "
        "whenever I open a program."
    )
)

if st.button(
    "Classify Request",
    type="primary",
    use_container_width=True
):

    if not user_request.strip():

        st.warning(
            "Please enter a support request before classifying."
        )

    else:

        # Predict the category
        prediction = model.predict([
            user_request.strip()
        ])[0]

        st.subheader("Prediction Result")

        if prediction == "Technology":

            st.success(
                "💻 Predicted Category: Technology"
            )

        elif prediction == "Billing":

            st.success(
                "💳 Predicted Category: Billing"
            )

        elif prediction == "Account Access":

            st.success(
                "🔐 Predicted Category: Account Access"
            )

st.divider()


# --------------------------------------------------
# EXAMPLE REQUESTS
# --------------------------------------------------

st.header("💡 Example Support Requests")

st.write(
    """

        else:

            st.info(
                f"Predicted Category: {prediction}"
            )

    Try these fictional support requests to see how the
    AI categorizes different problems.
    """
)

with st.expander("Example 1: Technology"):

    st.write(
        "My laptop keeps freezing when I try to open applications."
    )

with st.expander("Example 2: Billing"):

    st.write(
        "I was charged twice for my monthly subscription."
    )

with st.expander("Example 3: Account Access"):

    st.write(
        "I forgot my password and cannot sign into my account."
    )


st.divider()


# --------------------------------------------------
# HOW IT WORKS
# --------------------------------------------------

st.header("⚙️ How It Works")

st.markdown(
    """
    **1. Dataset**

    The application loads 90 fictional support requests
    from the existing tickets.csv file.

    **2. Training**

    The dataset is divided into 80% training data
    and 20% testing data.

    **3. Text Processing**

    TF-IDF converts written requests into numerical
    information that the machine learning model can understand.

    **4. Machine Learning**

    Logistic Regression learns patterns from the training
    requests and their assigned categories.

    **5. Prediction**

    When a new request is entered, the trained model
    predicts its most likely category.
    """
)


# --------------------------------------------------
# DISCLAIMER
# --------------------------------------------------

st.divider()

st.info(
    "Classroom prototype trained on fictional examples. "
    "Predictions may be incorrect. Unrelated requests may "
    "still receive a category."
)

st.caption(
    "HelpDesk AI | Educational Machine Learning Project"
)