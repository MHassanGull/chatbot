# app.py
from flask import Flask, request, jsonify, render_template
from rag_pipeline import load_url_to_pinecone, get_answer_from_question

app = Flask(__name__)

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/load_url", methods=["POST"])
def load_url():
    try:
        url = request.json.get("url")
        load_url_to_pinecone(url)
        return jsonify({"success": True})
    except Exception as e:
        return jsonify({"success": False, "error": str(e)})

@app.route("/get_answer", methods=["POST"])
def answer():
    try:
        question = request.json.get("question")
        answer = get_answer_from_question(question)
        return jsonify({"answer": answer})
    except Exception as e:
        return jsonify({"answer": "Error: " + str(e)})

if __name__ == "__main__":
    app.run(debug=True)
