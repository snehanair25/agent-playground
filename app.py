import streamlit as st
import pandas as pd
import uuid
from langchain_core.messages import HumanMessage
from agent import app as agent_graph
from tools import set_data

st.title("Budgeting Agent")
st.write("Upload your transactions and ask about your spending.")

# Give this browser session a stable thread_id so the graph's memory persists
# across messages within the same session
if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())

config = {"configurable": {"thread_id": st.session_state.thread_id}}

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

# Display history — pulled from the graph's own memory, not session_state
state = agent_graph.get_state(config)
if state.values:
    for msg in state.values.get("messages", []):
        role = "user" if isinstance(msg, HumanMessage) else "assistant"
        with st.chat_message(role):
            if hasattr(msg, "content") and msg.content:
                st.write(msg.content)

user_input = st.chat_input("Ask something like 'am I over budget on food?'")

if user_input:
    with st.chat_message("user"):
        st.write(user_input)

    result = agent_graph.invoke({"messages": [HumanMessage(content=user_input)]}, config=config)

    with st.chat_message("assistant"):
        st.write(result["messages"][-1].content)