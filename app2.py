import streamlit as st
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score

st.title("Will this customer BUY?")
st.write("My first deployed ML model - @Black578Eve")

X = [[10,5],[2,1],[15,8],[1,0],[20,10],[3,2],[12,6],[4,1],[18,9],[5,3]]
y = [1,0,1,0,1,0,1,0,1,0]

# Split data: train on some, test on the rest
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

model = DecisionTreeClassifier()
model.fit(X_train, y_train)

# Metrics
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred) * 100
precision = precision_score(y_test, y_pred, zero_division=0) * 100
recall = recall_score(y_test, y_pred, zero_division=0) * 100

st.subheader("Model Performance")
col1, col2, col3 = st.columns(3)
col1.metric("Accuracy", f"{accuracy:.0f}%")
col2.metric("Precision", f"{precision:.0f}%")
col3.metric("Recall", f"{recall:.0f}%")

st.divider()

minutes = st.slider("Minutes spent", 0, 30, 10)
clicks = st.slider("Number of clicks", 0, 15, 5)

if st.button("Predict"):
    result = model.predict([[minutes, clicks]])[0]
    if result == 1:
        st.success("This customer WILL BUY")
    else:
        st.error("This customer will NOT buy")