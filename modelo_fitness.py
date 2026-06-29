import json
import re
import random
import nltk
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

# Asegurar la descarga de las palabras funcionales como en tu libreta
nltk.download('stopwords', quiet=True)
palabras_funcionales = stopwords.words("spanish")

# 1. Función de Tokenización basada exactamente en tus clases
def tokenizar(texto):
    # Normalizar a minúsculas
    texto = texto.lower()
    # Extraer palabras usando la expresión regular de tu clase
    tokens = re.findall(r"[a-záéíóúñü]+", texto)
    return tokens

class ChatbotFitnessIA:
    def __init__(self):
        # Configurar el vectorizer usando tu tokenizador y tus palabras funcionales
        self.vectorizer = CountVectorizer(tokenizer=tokenizar, stop_words=palabras_funcionales)
        self.modelo = MultinomialNB()
        self.intents = []

    def entrenar(self, ruta_json):
        # Leer el archivo de respuestas JSON
        with open(ruta_json, 'r', encoding='utf-8') as f:
            datos = json.load(f)
            self.intents = datos['intents']
            
        corpus_entrenamiento = []
        etiquetas_entrenamiento = []
        
        # Llenar el corpus con los patrones del archivo de texto estructurado (JSON)
        for intent in self.intents:
            for patron in intent['patrones']:
                corpus_entrenamiento.append(patron)
                etiquetas_entrenamiento.append(intent['tag'])
                
        # 4. Matriz Count Vectorizer (Frecuencias)
        X = self.vectorizer.fit_transform(corpus_entrenamiento)
        y = etiquetas_entrenamiento
        
        # 5. Entrenar el algoritmo Naive Bayes
        self.modelo.fit(X, y)
        print("¡Modelo Naive Bayes entrenado con los algoritmos de clase!")

    def predecir_y_responder(self, texto_usuario):
        # Si el texto está vacío
        if not texto_usuario.strip():
            return "Por favor, escribe algo relacionado con fitness."

        # Transformar el texto del usuario usando la misma matriz del vectorizer
        X_new = self.vectorizer.transform([texto_usuario])
        
        # Predecir la categoría (tag)
        prediccion = self.modelo.predict(X_new)[0]
        
        # Seleccionar una respuesta aleatoria de la lista de la categoría ganadora
        for intent in self.intents:
            if intent['tag'] == prediccion:
                return random.choice(intent['respuestas'])
                
        return "No estoy seguro de cómo responder a eso, ¡pero sigue entrenando!"