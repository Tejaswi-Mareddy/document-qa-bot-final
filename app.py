from src.query import ask_question

print("\nDocument Q&A Bot")
print("Type 'exit' to quit\n")

while True:

    question = input("Question: ")

    if question.lower() == "exit":
        break

    answer, citations = ask_question(question)

    print("\nAnswer:")
    print(answer)

    print("\nSources:")

    for source in citations:
        print("-", source)

    print("\n")