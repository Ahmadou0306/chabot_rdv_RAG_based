# deploy 
# scp -i "C:\Users\ahmad\OneDrive\Documents\rdv_key_instance.pem" -r ./chatbot_rdv_sn ubuntu@35.180.227.249:/home/ubuntu/


# python -m pip install --upgrade pip

# pip install torch==2.7.1+cpu --index-url https://download.pytorch.org/whl/cpu

# pip install flask flask-cors langchain langchain_community sentence-transformers faiss-cpu openai

# flask run --host=0.0.0.0 --port=5000

#nohup flask run --host=0.0.0.0 --port=5000 > backend.log 2>&1 &

# pkill -f flask
# rm backend.log


from flask import Flask, request, jsonify
from services.rag_service import get_llm_response
from flask_cors import CORS


app = Flask(__name__)
CORS(app, resources={r"/*": {"origins": "*"}}, supports_credentials=True)

@app.route('/api/V1/chatbot', methods=['POST', 'OPTIONS'])
def chatbot():
    if request.method == 'OPTIONS':
        # Répondre manuellement au préflight
        response = jsonify({'status': 'OK (preflight)'})
        response.headers.add("Access-Control-Allow-Origin", "*")
        response.headers.add("Access-Control-Allow-Headers", "Content-Type")
        response.headers.add("Access-Control-Allow-Methods", "POST, OPTIONS")
        return response, 200

    data = request.get_json()
    if not data or "query" not in data:
        return jsonify({"error": "La clé 'query' est manquante dans la requête."}), 400

    question = data["query"]
    response = get_llm_response(question)
    return jsonify({"response": response})

if __name__ == '__main__':
  app.run(host='0.0.0.0', port=8000, debug=True)
