"""python -m support_agent "How do I cancel?" [--customer cust_001]"""
import argparse
import json

from .agent import SupportAgent
from .models import load_model

ap = argparse.ArgumentParser()
ap.add_argument("question")
ap.add_argument("--customer")
a = ap.parse_args()
print(json.dumps(SupportAgent(load_model()).ask(a.question, a.customer), indent=2))
