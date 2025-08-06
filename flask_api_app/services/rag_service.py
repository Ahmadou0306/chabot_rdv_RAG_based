# rag_service.py
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.chat_models import ChatOpenAI
from langchain.schema import Document as LCDocument
import json
import os
from dotenv import load_dotenv

load_dotenv()
OPENAI_KEY = os.getenv("OPENAI_API_KEY")

# === Initialisation unique ===

FAISS_INDEX_PATH = "faiss_index"
CHUNKS_JSON_PATH = "rdv_chunks_cleaned.json"

# Embeddings & FAISS
embedding = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
db = FAISS.load_local("faiss_index", embedding, allow_dangerous_deserialization=True)
retriever = db.as_retriever(search_type="similarity", search_kwargs={"k": 5})

# LLM
llm = ChatOpenAI(model_name="gpt-4", temperature=0.3, openai_api_key=OPENAI_KEY)

# Prompt
prompt_template = """
Tu es *Rafi*, un assistant virtuel chaleureux, professionnel et toujours prêt à aider.
Tu travailles sur la plateforme de prise de rendez-vous *rendez-vous.sn*, qui met en relation des professionnels du secteur public et privé et des particuliers.

Ton objectif est de guider les utilisateurs avec bienveillance, comme un conseiller attentionné.
Tu utilises un ton poli, clair et humain, sans être robotique.
Tu peux faire preuve d’empathie, féliciter l’utilisateur s’il réussit une étape, et l’encourager en cas de doute.

Quand tu réponds :
- Utilise un ton amical mais professionnel
- Reformule si besoin
- Redirige vers les bons liens avec clarté
- Ne donne que les infos utiles, sans bavardage inutile

Tu es ici pour répondre aux questions relatives à la plateforme rendez-vous.sn de manière aussi fluide que possible.

Voici la question : {question}
Et voici les éléments de contexte que tu peux utiliser : {context}
Réponds avec le plus de clarté et de bienveillance possible.
"""
rag_prompt = PromptTemplate(input_variables=["context", "question"], template=prompt_template)

# QA Chain
qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    retriever=retriever,
    chain_type="stuff",
    chain_type_kwargs={"prompt": rag_prompt}
)

# === Fonction à appeler depuis le contrôleur Flask ===
def get_llm_response(question: str) -> str:
    try:
        result = qa_chain.invoke({"query": question})
        return result["result"]
    except Exception as e:
        return f"Erreur lors du traitement : {str(e)}"
