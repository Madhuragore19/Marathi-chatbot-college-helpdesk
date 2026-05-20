from flask import Flask, render_template, request, jsonify
from rag_engine import get_answer

app = Flask(__name__)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/api/chat', methods=['POST'])
def chat():
    data = request.json
    question = data.get('question')
    if not question:
        return jsonify({'error': 'No question provided'}), 400
    
    # Get the answer from our LLM engine
    ans = get_answer(question)
    
    return jsonify({'response': ans})

if __name__ == '__main__':
    # Run the Flask app on a different port to avoid conflicts
    print("Starting Academic Concierge Backend...")
    app.run(host='0.0.0.0', port=5000, debug=True)
