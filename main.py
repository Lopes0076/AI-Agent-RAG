from dotenv import load_dotenv

load_dotenv()

from agent import answer

def main():
    while True:
        message = input("You: ")

        if message.lower() == "exit":
            print("Chatbot: Adeus!")
            break

        response = answer(message)

        print("Chatbot:", response)


if __name__ == "__main__":
    main()