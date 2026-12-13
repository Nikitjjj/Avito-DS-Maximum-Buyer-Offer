from src.baselines.candidates import candidates


def predict(chats):
    return [items[-1][1].text if (items := candidates(chat)) else "NONE"
            for chat in chats]
