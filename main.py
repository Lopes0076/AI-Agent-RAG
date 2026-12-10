from dotenv import load_dotenv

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

        response = answer(message)
        print("Chatbot:", response)


if __name__ == "__main__":
    main()