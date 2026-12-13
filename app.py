
import gradio as gr
import joblib
import os

model = joblib.load("model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

def predict(text):
    X = vectorizer.transform([text])
    prediction = model.predict(X)[0]
    return str(prediction)

demo = gr.Interface(
    fn=predict,
    inputs="text",
    outputs="text",
    title="News Classification System",
    description="Enter a news headline to predict its category."
)

if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=int(os.environ.get("PORT", 7860))
    )
