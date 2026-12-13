"""Task-specific prompts with head/tail retention and exact answers."""
from src.neural_utils import answer_labels
from src.data import NONE

INSTRUCTION = (
    'Извлеки максимальную цену, за которую ПОКУПАТЕЛЬ готов купить товар или услугу: '
    'его предложение, бюджет или приемлемую сумму. Если цен несколько, выбери самую высокую; '
    'для диапазона \u2014 верхнюю границу. Цены продавца, скидки, доставка и доплаты не считаются. '
    'Предложение покупателя учитывается даже при отказе продавца. Верни точную подстроку '
    'из сообщения покупателя, сохраняя регистр, пробелы, валюту и разрядность. '
    'Не включай слова «за», «до», «максимум» и завершающий вопросительный знак. '
    'Если подходящей цены нет, ответь NONE. Никаких объяснений.'
)


def prompt_ids(chat,tok,reserve,max_length=1024):
    body='\n'.join(('Продавец: ' if m.seller else 'Покупатель: ')+m.text for m in chat.messages)
    def encode(text):
        return tok.apply_chat_template([
            {'role':'system','content':INSTRUCTION},
            {'role':'user','content':f'Категория: {chat.vertical}\n\nЧат:\n{text}\n\nОтвет:'}],
            tokenize=True,add_generation_prompt=True,return_dict=False)
    limit=max_length-max(32,reserve)
    full=encode(body)
    if len(full)<=limit:return full
    tokens=tok.encode(body,add_special_tokens=False)
    keep=max(1,limit-len(encode(''))-8)
    while keep>0:
        head=max(1,keep//3);tail=max(1,keep-head)
        clipped=tok.decode(tokens[:head],clean_up_tokenization_spaces=False)+'\n...\n'+tok.decode(tokens[-tail:],clean_up_tokenization_spaces=False)
        ids=encode(clipped)
        if len(ids)<=limit:return ids
        keep-=max(1,len(ids)-limit)
    raise ValueError('Instruction exceeds context budget')


def training_row(chat,tok,max_length=1024):
    answer=tok.encode(chat.target,add_special_tokens=False)
    prompt=prompt_ids(chat,tok,len(answer)+1,max_length)
    return answer_labels(prompt,answer,tok.eos_token_id)
