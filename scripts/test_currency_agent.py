import sys
import os
from loguru import logger

# Add project root to path
sys.path.append(os.getcwd())

from src.tools.currency_tool import get_exchange_rate
from src.agents.currency_agent import CurrencyAgent

def test_tool():
    print("--- Testing Currency Tool ---")
    # Test USD to IDR
    result = get_exchange_rate.invoke({"base_currency": "USD", "target_currency": "IDR"})
    print(f"Result (USD->IDR): {result}")
    
    # Test Summary
    result_summary = get_exchange_rate.invoke({"base_currency": "EUR"})
    print(f"Result (EUR Summary): {result_summary}")

def test_agent():
    print("\n--- Testing Currency Agent ---")
    agent = CurrencyAgent()
    logs = []
    task = "What is the exchange rate from USD to IDR?"
    result = agent.run(task, logs)
    print(f"Agent Result: {result}")
    print("Logs:")
    for l in logs:
        print(f"  {l}")

if __name__ == "__main__":
    try:
        test_tool()
        test_agent()
    except Exception as e:
        print(f"Error during test: {e}")
