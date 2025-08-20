import pandas as pd
from openai import OpenAI
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np

# 1. Cargar dataset de FAQ
df = pd.read_csv("faq.csv")  # asegúrate de que tenga columnas: Question, Answer

# 2. Inicializar cliente OpenAI
client = OpenAI(api_key="TU_API_KEY")  # 👉 pon tu API key aquí

# 3. Modelo de embeddings (local con sentence-transformers)
embedder = SentenceTransformer("all-MiniLM-L6-v2")

# 4. Crear embeddings de las preguntas
question_embeddings = embedder.encode(df["Question"].tolist(), convert_to_numpy=True)

# 5. Crear índice FAISS
index = faiss.IndexFlatL2(question_embeddings.shape[1])
index.add(question_embeddings)

# 6. Función para buscar la mejor respuesta
def buscar_respuesta(pregunta):
    # Convertir la pregunta del usuario a embedding
    query_vec = embedder.encode([pregunta], convert_to_numpy=True)
    
    # Buscar en FAISS la pregunta más parecida
    D, I = index.search(query_vec, k=1)  # top 1 coincidencia
    
    # Devolver la respuesta asociada
    return df.iloc[I[0][0]]["Answer"]

# 7. Bucle de chat
print("Chatbot FAQ iniciado. Escribe 'salir' para terminar.")
while True:
    user_input = input("Tú: ")
    if user_input.lower() == "salir":
        print("Chatbot: ¡Hasta luego!")
        break
    
    # Buscar la respuesta en el CSV
    respuesta = buscar_respuesta(user_input)
    
    # Pasar la respuesta a GPT para hacerla más natural
    prompt = f"Responde de forma natural a la pregunta del usuario usando esta información:\n{respuesta}"
    
    completion = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}]
    )
    
    print("Chatbot:", completion.choices[0].message.content)
