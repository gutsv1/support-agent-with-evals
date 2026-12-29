"""python -m support_agent "How do I cancel?" [--customer cust_001]"""
import argparse
import json

from .agent import SupportAgent
from .config import Settings

ap = argparse.ArgumentParser()
ap.add_argument("question")
ap.add_argument("--customer")
a = ap.parse_args()
print(json.dumps(SupportAgent.from_settings(Settings.load()).ask(a.question, a.customer), indent=2))
