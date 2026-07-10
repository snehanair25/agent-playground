import streamlit as st
import pandas as pd
from langchain_core.messages import HumanMessage
from agent import app as agent_graph
from tools import set_data

st.title("Budgeting Agent")
st.write("Upload an Excel file with a 'transactions' sheet and a 'budget' sheet.")

uploaded_file = st.file_uploader(
    "Upload .xlsx (sheet 'transactions': date, description, category, amount | sheet 'budget': category, limit)",
    type="xlsx"
)

if uploaded_file is not None:
    transactions = pd.read_excel(uploaded_file, sheet_name="transactions")
    budget = pd.read_excel(uploaded_file, sheet_name="budget")
    set_data(transactions, budget)

    st.success(f"Loaded {len(transactions)} transactions and {len(budget)} budget categories.")
    col1, col2 = st.columns(2)
    with col1:
        st.write("Transactions")
        st.dataframe(transactions.head())
    with col2:
        st.write("Budget")
        st.dataframe(budget)

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    role = "user" if isinstance(msg, HumanMessage) else "assistant"
    with st.chat_message(role):
        if hasattr(msg, "content") and msg.content:
            st.write(msg.content)

user_input = st.chat_input("Ask something like 'am I over budget on food?'")

if user_input:
    with st.chat_message("user"):
        st.write(user_input)

    st.session_state.messages.append(HumanMessage(content=user_input))
    result = agent_graph.invoke({"messages": st.session_state.messages})
    st.session_state.messages = result["messages"]

    with st.chat_message("assistant"):
        st.write(result["messages"][-1].content)