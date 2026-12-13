from src.amounts import offers, amount_value


def candidates(chat):
    """Keep original text and offsets; normalize values only for comparison."""
    return [(i, span) for i, message in enumerate(chat.messages)
            if not message.seller for span in offers(message.text, True)]


def value(span):
    return amount_value(span.text, True) or 0.0


def context(chat, index, span):
    text = chat.messages[index].text
    nearby = " ".join(
        ("SELLER " if message.seller else "BUYER ") + message.text
        for message in chat.messages[max(0, index - 1):index + 2]
    )
    return (f"{chat.vertical} LEFT {text[max(0, span.start - 100):span.start]} "
            f"PRICE {span.text} RIGHT {text[span.end:span.end + 100]} CONTEXT {nearby}")
