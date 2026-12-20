"""Post a Cloud API-shaped message to a running app and print the bot's answer.

This is the proof that the inbound side works without a Meta account: it builds
the same JSON shape Meta posts, sends it to the app's own /webhook, and shows
the question the bot read and the answer it produced. Nothing leaves the machine
and nothing is sent to a real number unless a Cloud API token is configured, in
which case the reply goes out through the same path a real one would.

    python -m pathguard run --config configs/urban_junction.json --port 8090
    python scripts/simulate_webhook.py --ask "where am i"
    python scripts/simulate_webhook.py --ask "vehicle 23" --ask "how far is the crossing"
"""
import argparse
import json
import urllib.parse
import urllib.request

PHONE_NUMBER_ID = "1577811672075903"          # the shape Meta posts; not called
SENDER = "918939928333"


def payload(question: str) -> dict:
    return {
        "object": "whatsapp_business_account",
        "entry": [{
            "id": "102290129340398",
            "changes": [{
                "field": "messages",
                "value": {
                    "messaging_product": "whatsapp",
                    "metadata": {"display_phone_number": "15551882474",
                                 "phone_number_id": PHONE_NUMBER_ID},
                    "contacts": [{"profile": {"name": "Walker"}, "wa_id": SENDER}],
                    "messages": [{
                        "from": SENDER,
                        "id": "wamid.SIMULATED",
                        "timestamp": "1797777000",
                        "type": "text",
                        "text": {"body": question},
                    }],
                },
            }],
        }],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8090")
    ap.add_argument("--verify-token", default="", help="also exercise the GET handshake")
    ap.add_argument("--ask", action="append", default=[], help="a question to send; repeatable")
    ap.add_argument("--location", default="", help="share a pin instead: LAT,LON")
    args = ap.parse_args()

    if args.verify_token:
        query = urllib.parse.urlencode({
            "hub.mode": "subscribe",
            "hub.verify_token": args.verify_token,
            "hub.challenge": "1158201444",
        })
        with urllib.request.urlopen(f"{args.url}/webhook?{query}", timeout=10) as r:
            print(f"handshake: {r.status} {r.read().decode()}")

    if args.location:
        lat, _, lon = args.location.partition(",")
        body = {
            "entry": [{"changes": [{"value": {"messages": [{
                "from": SENDER, "id": "wamid.SIMULATED.LOC", "type": "location",
                "location": {"latitude": float(lat), "longitude": float(lon),
                             "name": "shared corner", "address": ""},
            }]}}]}],
        }
        request = urllib.request.Request(
            f"{args.url}/webhook",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=10) as r:
            out = json.loads(r.read().decode() or "{}")
        for reply in out.get("replies") or []:
            print(f"shared:   {args.location}")
            print(f"answered: {reply['answer']}")
            print(f"delivered to {reply['from']}: {reply['delivered']}")

    questions = args.ask or ([] if args.location else ["where am i"])
    for question in questions:
        request = urllib.request.Request(
            f"{args.url}/webhook",
            data=json.dumps(payload(question)).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=10) as r:
            body = json.loads(r.read().decode() or "{}")
        for reply in body.get("replies") or []:
            print(f"asked:    {reply['question']}")
            print(f"answered: {reply['answer']}")
            print(f"delivered to {reply['from']}: {reply['delivered']}")
        if not body.get("replies"):
            print(f"no reply: {body}")


if __name__ == "__main__":
    main()
