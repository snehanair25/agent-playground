import pandas as pd
from langchain_core.tools import tool

transactions_df = None
budget_df = None

def set_data(transactions, budget):
    global transactions_df, budget_df
    transactions_df = transactions
    budget_df = budget

@tool
def get_spending_by_category() -> str:
    """Returns total spending per category from the uploaded transactions."""
    if transactions_df is None:
        return "No transaction data has been uploaded yet."
    summary = transactions_df.groupby("category")["amount"].sum()
    return summary.to_string()

@tool
def check_overspending() -> str:
    """Compares spending per category against the budget limits from the budget sheet and flags categories that are over budget."""
    if transactions_df is None or budget_df is None:
        return "Transaction or budget data hasn't been uploaded yet."

    spending = transactions_df.groupby("category")["amount"].sum()
    limits = budget_df.set_index("category")["limit"]

    lines = []
    all_categories = set(spending.index) | set(limits.index)
    for category in sorted(all_categories):
        spent = spending.get(category, 0)
        limit = limits.get(category)
        if limit is None:
            lines.append(f"{category}: spent ${spent:.2f} (no budget limit set)")
        elif spent > limit:
            lines.append(f"{category}: OVER budget — spent ${spent:.2f}, limit ${limit:.2f}")
        else:
            lines.append(f"{category}: within budget — spent ${spent:.2f}, limit ${limit:.2f}")
    return "\n".join(lines)