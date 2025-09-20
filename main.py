from transformers import AutoTokenizer, AutoModelForCausalLM

# Initialize Hugging Face model for general conversation
tokenizer = AutoTokenizer.from_pretrained("ibm-granite/granite-3.3-2b-instruct")
model = AutoModelForCausalLM.from_pretrained("ibm-granite/granite-3.3-2b-instruct")

# Simple database for finance data (can be extended)
user_data = {
    "name": "John Doe",
    "account_balance": 5000.0,
    "expenses": {
        "groceries": 150.0,
        "rent": 1000.0,
        "utilities": 200.0,
        "entertainment": 100.0,
    },
    "income": 3500.0
}

# Simple function to check if input matches a pattern (e.g., account balance)
def respond_to_query(query):
    query = query.lower()

    if "balance" in query or "account" in query:
        return f"Your account balance is ${user_data['account_balance']}."
    elif "expenses" in query:
        total_expenses = sum(user_data['expenses'].values())
        return f"Your total expenses are ${total_expenses}."
    elif "income" in query:
        return f"Your monthly income is ${user_data['income']}."
    elif "groceries" in query:
        return f"Your groceries expenses are ${user_data['expenses']['groceries']}."
    elif "rent" in query:
        return f"Your rent expenses are ${user_data['expenses']['rent']}."
    elif "utilities" in query:
        return f"Your utilities expenses are ${user_data['expenses']['utilities']}."
    elif "entertainment" in query:
        return f"Your entertainment expenses are ${user_data['expenses']['entertainment']}."
    elif "save" in query:
        savings = user_data['income'] - sum(user_data['expenses'].values())
        return f"You have ${savings} left after expenses this month."
    elif "goodbye" in query or "bye" in query:
        return "Goodbye! Have a great day."
    elif "hello" in query or "hi" in query:
        return f"Hello, {user_data['name']}! How can I assist you with your finances today?"
    else:
        return None

# Function to handle general conversation with the Hugging Face model
def handle_general_conversation(user_input):
    messages = [{"role": "user", "content": user_input}]
    inputs = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    ).to(model.device)

    outputs = model.generate(**inputs, max_new_tokens=40)
    return tokenizer.decode(outputs[0][inputs["input_ids"].shape[-1]:])

# Main chatbot loop
def finance_chatbot():
    print(f"Welcome to your personal finance assistant, {user_data['name']}!")
    print("Ask me anything about your finances. Type 'goodbye' to exit.")

    while True:
        user_input = input("You: ")

        # Check if the user wants to end the conversation
        if "goodbye" in user_input.lower() or "bye" in user_input.lower():
            print("Bot: Goodbye! Take care of your finances!")
            break
        
        # First, try to handle finance-related queries
        response = respond_to_query(user_input)
        
        if response:
            print(f"Bot: {response}")
        else:
            # If the query is not finance-related, use the general language model
            print("Bot: I'm not sure about that. Let me get you a response.")
            response = handle_general_conversation(user_input)
            print(f"Bot: {response}")

if __name__ == "__main__":
    finance_chatbot()
