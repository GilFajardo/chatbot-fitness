import os
from dotenv import load_dotenv
import discord
from discord.ext import commands
from modelo_fitness import ChatbotFitnessIA

# 1. ESTO VA ARRIBA: Cargar el archivo .env oculto de tu carpeta
ruta_actual = os.path.dirname(os.path.abspath(__file__))
ruta_env = os.path.join(ruta_actual, '.env')
load_dotenv(ruta_env)

# Configuración de los permisos (Intents) de Discord
intents = discord.Intents.default()
intents.message_content = True  # Requerido para leer los mensajes del canal

bot = commands.Bot(command_prefix="!", intents=intents)

# Instanciar y entrenar el modelo de IA
chatbot_ia = ChatbotFitnessIA()
chatbot_ia.entrenar('responses.json')

@bot.event
async def on_ready():
    print(f'=== Chatbot de Fitness listo ===')
    print(f'Conectado como: {bot.user.name}')
    print(f'ID: {bot.user.id}')
    print(f'=================================')

@bot.event
async def on_message(message):
    if message.author == bot.user:
        return

    if not message.content.startswith('!'):
        respuesta_bot = chatbot_ia.predecir_y_responder(message.content)
        await message.channel.send(respuesta_bot)

    await bot.process_commands(message)

# 2. ESTO VA AL FINAL: En lugar del texto plano, jalamos el token de forma segura
TOKEN = os.getenv("DISCORD_TOKEN")
bot.run(TOKEN)