"""The labelled questions. 'article' is the right help article, or null if none answers it."""
import json
from pathlib import Path

DEV = {
 "billing-cycle": ["When does my card get charged?", "Where can I find old invoices?", "Do you bill yearly or every month?"],
 "refunds": ["Can I get my money back?", "I was charged yesterday and changed my mind, is it refundable?"],
 "cancel": ["How do I stop my subscription?", "What happens to my data after I leave?"],
 "plans": ["How many staff can I add on the cheapest tier?", "Which package lets me have three shops?"],
 "sms-reminders": ["When do clients get a text before their visit?", "Can customers opt out of texts?"],
 "calendar-sync": ["My Outlook events are not showing up", "Does it work with Google Calendar?"],
 "password-reset": ["I can't log in, I forgot my password", "The reset email never arrived"],
 "two-factor": ["How do I secure my login with an authenticator?", "I lost my phone and cannot get my code"],
 "booking-page": ["Can I put my logo on the page clients book through?", "How do I add booking to my website?"],
 "no-shows": ["Clients keep not turning up, what can I do?", "Can I take a deposit when someone books?"],
 "api": ["What is the rate limit for developers?", "Do you send webhooks when a booking changes?"],
 "export": ["Can I download my client list as a spreadsheet?", "How long does a data download take?"],
 None: ["Do you integrate with Zoom?", "Is there an Android app?", "Can I pay with PayPal?", "What is your head office address?",
        "Do you support payroll for my staff?", "Can I send email marketing campaigns?", "Are you HIPAA certified?",
        "What's a good recipe for dinner tonight?", "Can you translate the booking page into Urdu?",
        "Do you offer a discount for charities?", "Is there a phone number for sales?", "Can I sell gift cards?"],
}
TEST = {
 "billing-cycle": ["What day of the month do you take payment?", "Who receives the invoice email?", "How is an annual subscription charged?"],
 "refunds": ["I want a refund for my yearly plan", "Are renewal payments refundable?"],
 "cancel": ["I want to close my subscription", "If I cancel today do I lose access right away?"],
 "plans": ["Is API access part of the Starter plan?", "What is the maximum number of locations on Team?"],
 "sms-reminders": ["Can I change how early reminders go out?", "Are SMS messages included in my tier?"],
 "calendar-sync": ["How often does the calendar update?", "Appointments are missing from Google"],
 "password-reset": ["How long is the password link good for?", "Locked out, need a new password"],
 "two-factor": ["Where do I enable 2FA?", "What are recovery codes for?"],
 "booking-page": ["Can each branch have a separate booking link?", "How do I change the colours customers see?"],
 "no-shows": ["Do I need Stripe to charge for missed appointments?", "Can I keep the money if a client doesn't arrive?"],
 "api": ["Where do I create an API key?", "I am getting error 429"],
 "export": ["How do I get a CSV of appointments?", "Who gets the file when I export a lot of data?"],
 None: ["Do you have a Slack integration?", "Can two people edit one appointment at once offline?", "Do you accept Bitcoin?",
        "Who is your CEO?", "Can I rent equipment through you?", "Do you have an inventory system for products?",
        "What's the weather in Lahore?", "Can I record video calls with clients?", "Is there a student discount?",
        "Do you integrate with QuickBooks?", "Can my clients pay in instalments?", "Do you provide website hosting?"],
}
for name, split in (("dev", DEV), ("test", TEST)):
    rows = [{"q": q, "article": a} for a, qs in split.items() for q in qs]
    Path(__file__).with_name(f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(name, len(rows))
