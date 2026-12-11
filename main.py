from dotenv import load_dotenv
from httpx import RequestError
from ollama import ResponseError

load_dotenv()

from agent import answer, reset


def main():
    while True:
        message = input("You: ").strip()

        if not message:
            continue

        if message.lower() == "exit":
            print("Chatbot: Adeus!")
            break

        if message.lower() == "reset":
            reset()
            print("Chatbot: Memória limpa com sucesso.")
            continue

        try:
            response = answer(message)
            print("Chatbot:", response)

        except RequestError:
            print("Chatbot: Erro de ligação. Verifica a VPN e tenta novamente.")

        except ResponseError as e:
            print(f"Chatbot: Erro da gateway: {e}")


if __name__ == "__main__":
    main()