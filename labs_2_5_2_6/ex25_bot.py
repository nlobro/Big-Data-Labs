import os
from telegram import Update
from telegram.ext import Application, CommandHandler, MessageHandler, ContextTypes, filters
from ex25 import clean_text, load_csv, fit_all

texts, labels = load_csv('Data_extra.csv')
model = fit_all(texts, labels)


async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(
        'Отправьте текст статьи. Я определю рубрику: Кулинария, Компьютерные игры или High tech.'
    )


async def classify(update: Update, context: ContextTypes.DEFAULT_TYPE):
    message = update.message.text
    text = clean_text(message)
    if not text:
        await update.message.reply_text('Отправьте текст с русскими словами.')
        return
    rubric = model.predict([text])[0]
    await update.message.reply_text('Рубрика: ' + rubric)


if __name__ == '__main__':
    token = os.environ.get('TELEGRAM_BOT_TOKEN')
    if not token:
        raise SystemExit('Укажите TELEGRAM_BOT_TOKEN через переменную окружения.')
    app = Application.builder().token(token).build()
    app.add_handler(CommandHandler('start', start))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, classify))
    app.run_polling()
