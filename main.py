import os
from dotenv import load_dotenv
from kb_loader import load_kb
from rag import RAG
from gigachat import GigaChat
from gigachat.models import Chat, Messages, MessagesRole

load_dotenv()
GIGACHAT_API_KEY = os.getenv('GIGACHAT_API_KEY')


def ask_gigachat(prompt):
    try:
        messages = [Messages(role=MessagesRole.SYSTEM, content='You are a helpful assistant.'),
                    Messages(role=MessagesRole.USER, content=prompt)]
        payload = Chat(messages=messages, temperature=0.0, max_tokens=512, model='GigaChat-2')
        with GigaChat(credentials=GIGACHAT_API_KEY, scope='GIGACHAT_API_PERS', verify_ssl_certs=False) as giga:
            resp = giga.chat(payload)
            text = ''
            if hasattr(resp, 'choices') and len(resp.choices) > 0:
                c = resp.choices[0]
                if hasattr(c, 'message') and c.message and hasattr(c.message, 'content'):
                    text = c.message.content
            return text
    except Exception as e:
        print(f"Error: {e}")
        return "Sorry, error occurred."

if __name__ == '__main__':
    print("Loading KB...")
    chunks = load_kb()
    rag = RAG(chunks)
    print("KB loaded. Ready for questions.\n")

    while True:
        q = input("User: ")
        if q.lower() in ('exit', 'quit'):
            break
        retrieved = rag.retrieve(q)
        prompt = rag.build_prompt(q, retrieved)
        answer = ask_gigachat(prompt)
        print("Bot:", answer)
