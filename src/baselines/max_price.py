from src.baselines.candidates import candidates, value


def predict(chats):
    return [max(items, key=lambda item: value(item[1]))[1].text
            if (items := candidates(chat)) else "NONE" for chat in chats]
