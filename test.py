# test_api.py
import requests

url = "http://35.180.227.249:5000/api/V1/chatbot"
headers = {"Content-Type": "application/json"}
payload = {
    "query": "Comment prendre rendez-vous avec Assane BA"
}


response = requests.post(url, json=payload, headers=headers)

print("Statut HTTP:", response.status_code)
print("Réponse JSON:", response.json())



