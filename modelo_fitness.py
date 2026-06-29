import json
import random
import warnings
import nltk
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

warnings.filterwarnings("ignore")
nltk.download('punkt_tab', quiet=True)
nltk.download('stopwords', quiet=True)

palabras_funcionales = nltk.corpus.stopwords.words("spanish")

# ─────────────────────────────────────────────────────────────
# FUNCIONES DE CLASE
# ─────────────────────────────────────────────────────────────

def tokenizar(texto):
    puntuacion = '!"#$%&\'()*+,-./:;<=>?@[\\]^_`{|}~¿¡'
    tokens = nltk.word_tokenize(texto.lower(), "spanish")
    tokens_limpios = []
    for token in tokens:
        token = token.strip(puntuacion)
        if token and token not in palabras_funcionales:
            tokens_limpios.append(token)
    return tokens_limpios

def stemmizar(tokens):
    stemmer = nltk.stem.SnowballStemmer("spanish")
    return [stemmer.stem(token) for token in tokens]

def tokenizar_y_stemmizar(texto):
    tokens = tokenizar(texto)
    stems  = stemmizar(tokens)
    return stems

# ─────────────────────────────────────────────────────────────
# HELPERS DE IMPRESIÓN
# ─────────────────────────────────────────────────────────────

SEP  = "─" * 52
SEP2 = "═" * 52

def sec(titulo):
    print(f"\n┌{'─'*50}┐")
    print(f"│  {titulo:<48}│")
    print(f"└{'─'*50}┘")

def fila(etiqueta, valor):
    print(f"  {'·'} {etiqueta:<22} {valor}")

# ─────────────────────────────────────────────────────────────
# CHATBOT
# ─────────────────────────────────────────────────────────────

class ChatbotFitnessIA:
    def __init__(self):
        self.vectorizer = CountVectorizer(tokenizer=tokenizar_y_stemmizar)
        self.modelo     = MultinomialNB()
        self.intents    = []

    def entrenar(self, ruta_json):
        print(f"\n{SEP2}")
        print("  ENTRENANDO CHATBOT FITNESS IA")
        print(SEP2)

        with open(ruta_json, 'r', encoding='utf-8') as f:
            datos = json.load(f)
        self.intents = datos['intents']

        corpus, etiquetas = [], []
        for intent in self.intents:
            for patron in intent['patrones']:
                corpus.append(patron)
                etiquetas.append(intent['tag'])

        print(f"\n  Categorías encontradas en JSON:")
        for intent in self.intents:
            print(f"    [{intent['tag']}]  →  {len(intent['patrones'])} patrones")

        print(f"\n  Total corpus de entrenamiento: {len(corpus)} frases")

        # CountVectorizer
        print(f"\n  Construyendo matriz CountVectorizer...")
        X = self.vectorizer.fit_transform(corpus)
        vocab = self.vectorizer.get_feature_names_out()
        print(f"    Forma de la matriz : {X.shape}  (frases × stems)")
        print(f"    Vocabulario (stems): {len(vocab)} palabras únicas")
        print(f"    Muestra de stems   : {list(vocab[:10])}")

        # Naive Bayes
        print(f"\n  Entrenando Naive Bayes...")
        self.modelo.fit(X, etiquetas)
        print(f"    Clases aprendidas  : {list(self.modelo.classes_)}")
        print(f"\n  ✅ ¡Listo!\n{SEP2}\n")

    def predecir_y_responder(self, texto_usuario):
        if not texto_usuario.strip():
            return "Por favor, escribe algo."

        # ── PASO 1: Limpieza + Tokenización ──────────────────
        sec("PASO 1 · TOKENIZACIÓN")
        tokens_raw = nltk.word_tokenize(texto_usuario.lower(), "spanish")
        fila("Texto original:",    f'"{texto_usuario}"')
        fila("Texto en lower:",    f'"{texto_usuario.lower()}"')
        fila("Tokens raw:",        tokens_raw)

        # ── PASO 2: Quitar stopwords ──────────────────────────
        sec("PASO 2 · QUITAR PALABRAS FUNCIONALES")
        tokens_limpios = tokenizar(texto_usuario)
        eliminadas = [t for t in tokens_raw if t in palabras_funcionales]
        fila("Eliminadas:",        eliminadas if eliminadas else "(ninguna)")
        fila("Tokens restantes:",  tokens_limpios)

        # ── PASO 3: Stemming ──────────────────────────────────
        sec("PASO 3 · NORMALIZACIÓN (STEMMING)")
        stems = stemmizar(tokens_limpios)
        for original, stem in zip(tokens_limpios, stems):
            arrow = "  →" if original != stem else "  = "
            print(f"      {original:<20}{arrow}  {stem}")
        if not stems:
            print("      (sin tokens para stemmizar)")

        # ── PASO 4: CountVectorizer ───────────────────────────
        sec("PASO 4 · MATRIZ COUNT VECTORIZER")
        X_new = self.vectorizer.transform([texto_usuario])
        vocab = self.vectorizer.get_feature_names_out()
        vector = X_new.toarray()[0]
        presentes = [(vocab[i], int(vector[i])) for i in vector.nonzero()[0]]
        if presentes:
            print(f"  {'STEM':<22} FRECUENCIA")
            print(f"  {'─'*22} {'─'*10}")
            for stem, freq in presentes:
                barra = "█" * freq
                print(f"  {stem:<22} {freq}  {barra}")
        else:
            print("  (ningún stem coincide con el vocabulario entrenado)")
        print(f"\n  Forma del vector: {X_new.shape}")

        # ── PASO 5: Naive Bayes ───────────────────────────────
        sec("PASO 5 · PREDICCIÓN NAIVE BAYES")
        probabilidades = self.modelo.predict_proba(X_new)[0]
        clases         = self.modelo.classes_
        prediccion     = self.modelo.predict(X_new)[0]
        max_prob       = probabilidades.max()

        print(f"  {'CATEGORÍA':<20} {'PROBABILIDAD':<14} BARRA")
        print(f"  {'─'*20} {'─'*14} {'─'*15}")
        for clase, prob in sorted(zip(clases, probabilidades), key=lambda x: -x[1]):
            barra    = "█" * int(prob * 20)
            marcador = " ◄ GANADORA" if clase == prediccion else ""
            print(f"  {clase:<20} {prob*100:>6.1f}%        {barra}{marcador}")

        # ── PASO 6: Respuesta ─────────────────────────────────
        sec("PASO 6 · SELECCIÓN DE RESPUESTA")
        if max_prob < 0.30:
            fila("Confianza:", f"{max_prob*100:.1f}%  →  BAJO UMBRAL (< 30%)")
            respuesta = "No entendí bien eso. ¿Puedes ser más específico? 💪"
        else:
            fila("Categoría ganadora:", prediccion)
            fila("Confianza:",          f"{max_prob*100:.1f}%")
            for intent in self.intents:
                if intent['tag'] == prediccion:
                    respuesta = random.choice(intent['respuestas'])
                    fila("Respuestas disponibles:", len(intent['respuestas']))
                    fila("Respuesta elegida:",      f'"{respuesta}"')
                    break

        print(f"\n{SEP2}")
        return respuesta


# ─────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    bot = ChatbotFitnessIA()
    bot.entrenar("intents.json")

    print("🏋️  ChatBot Fitness IA  —  escribe 'salir' para terminar\n")
    while True:
        entrada = input("Tú: ").strip()
        if not entrada:
            continue
        if entrada.lower() == "salir":
            print("Bot: ¡Hasta luego! No olvides hidratarte 💧")
            break

        respuesta = bot.predecir_y_responder(entrada)
        print(f"\n🤖  Bot: {respuesta}\n")
        print(SEP2 + "\n")
