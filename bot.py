
import os
import re
import string
import pickle
from pathlib import Path

import torch
import torch.nn as nn

from dotenv import load_dotenv
from telegram import Update
from telegram.ext import (
    ApplicationBuilder,
    CommandHandler,
    MessageHandler,
    ContextTypes,
    filters
)


# Пути к файлам
PROJECT_DIR = Path(__file__).parent
RUNS_DIR = PROJECT_DIR / "runs"

# Загружаем токен
load_dotenv(PROJECT_DIR / ".env")
BOT_TOKEN = os.getenv("BOT_TOKEN")

if not BOT_TOKEN:
    raise ValueError("Не найден BOT_TOKEN в файле .env")


# Устройство
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# Загружаем данные для обработки текста
with open(RUNS_DIR / "bot_data.pkl", "rb") as file:
    bot_data = pickle.load(file)

vocab_to_int = bot_data["vocab_to_int"]
stop_words = bot_data["stop_words"]
SEQ_LEN = bot_data["SEQ_LEN"]


# Архитектура LSTM
class LSTMModel(nn.Module):
    def __init__(self, vocab_size, embedding_dim=16, hidden_size=32):
        super().__init__()

        self.embedding = nn.Embedding(vocab_size, embedding_dim)

        self.lstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_size,
            num_layers=2,
            batch_first=True,
            bidirectional=True
        )

        self.fc = nn.Linear(hidden_size * 2, 1)

    def forward(self, x):
        x = self.embedding(x)
        output, (hidden, cell) = self.lstm(x)

        hidden_forward = hidden[-2]
        hidden_backward = hidden[-1]

        x = torch.cat((hidden_forward, hidden_backward), dim=1)
        x = self.fc(x)

        return x


# Загружаем обученную модель
model = LSTMModel(
    vocab_size=len(vocab_to_int),
    embedding_dim=16,
    hidden_size=32
).to(device)

state_dict = torch.load(
    RUNS_DIR / "model_lstm_last_words.pth",
    map_location=device
)

model.load_state_dict(state_dict)
model.eval()


# Предобработка текста
def data_preprocessing(text: str) -> str:
    text = text.lower()
    text = re.sub('<.*?>', '', text)
    text = ''.join([c for c in text if c not in string.punctuation])
    text = [word for word in text.split() if word not in stop_words]
    text = ' '.join(text)

    return text


# Классификация отзыва
def predict_sentence(text: str) -> str:
    text = data_preprocessing(text)

    review_int = [
        vocab_to_int[word]
        for word in text.split()
        if word in vocab_to_int
    ]

    # Оставляем последние SEQ_LEN слов
    review_int = review_int[-SEQ_LEN:]

    # Добавляем нули слева
    review_int = [0] * (SEQ_LEN - len(review_int)) + review_int

    features = torch.tensor(
        [review_int],
        dtype=torch.long,
        device=device
    )

    with torch.no_grad():
        output = model(features)
        prediction = (torch.sigmoid(output) >= 0.5).item()

    if prediction == 1:
        return "Положительный отзыв 😊"

    return "Отрицательный отзыв 🙁"


# Команда /start
async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(
        "Привет! Отправь мне текст отзыва, "
        "и я определю его тональность: положительную или отрицательную."
    )


# Обработка сообщений
async def handle_message(
    update: Update,
    context: ContextTypes.DEFAULT_TYPE
):
    user_text = update.message.text

    result = predict_sentence(user_text)

    await update.message.reply_text(result)


# Запуск бота
def main():
    application = ApplicationBuilder().token(BOT_TOKEN).build()

    application.add_handler(CommandHandler("start", start))

    application.add_handler(
        MessageHandler(filters.TEXT & ~filters.COMMAND, handle_message)
    )

    print("Telegram-бот запущен!")

    application.run_polling()


if __name__ == "__main__":
    main()
