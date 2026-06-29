import discord
from discord.ext import commands
from modelo_fitness import ChatbotFitnessIA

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
    # Prevenir que el bot responda a sus propios mensajes
    if message.author == bot.user:
        return

    # Responder a los mensajes normales del canal (que no sean comandos con !)
    if not message.content.startswith('!'):
        # Pasar el texto por el pipeline que limpia, tokeniza, vectoriza y predice
        respuesta_bot = chatbot_ia.predecir_y_responder(message.content)
        
        # Enviar la respuesta seleccionada del JSON al canal de Discord
        await message.channel.send(respuesta_bot)

    # Procesar comandos extras en caso de que los agregues más adelante
    await bot.process_commands(message)

# Coloca aquí tu Token privado de Discord Developer Portal
TOKEN = "TU_DISCORD_TOKEN_AQUI"
bot.run(TOKEN)