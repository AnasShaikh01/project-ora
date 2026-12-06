"""
Deterministic generator for Project Ora dataset (217 messages, 53 promises, lifecycle events, and scenario splits).
Run: python scripts/build_dataset.py
"""

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

IST = timezone(timedelta(hours=5, minutes=30))
DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def iso(year: int, month: int, day: int, hour: int, minute: int, second: int = 0) -> str:
    return datetime(year, month, day, hour, minute, second, tzinfo=IST).isoformat()


def build_dataset():
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    messages = []
    promises = []
    events = []

    p_counter = 1

    def add_msg(
        mid: str,
        scenario: str,
        source: str,
        thread: str,
        sender: str,
        recipients: list[str],
        ts: str,
        text: str,
        attachments: list[str] | None = None,
    ) -> str:
        assert sender not in recipients, f"Sender {sender} cannot be in recipients for {mid}"
        messages.append(
            {
                "id": mid,
                "scenario_id": scenario,
                "source": source,
                "thread": thread,
                "sender": sender,
                "recipients": recipients,
                "timestamp": ts,
                "text": text,
                "attachments": attachments or [],
            }
        )
        return mid

    def add_promise(
        mid: str,
        owner: str,
        counterparty: str | None,
        action: str,
        due_raw: str | None,
        due_iso: str | None,
        span: str,
        hedged: bool = False,
        status_final: str = "pending",
    ) -> str:
        nonlocal p_counter
        pid = f"P{p_counter:03d}"
        p_counter += 1
        promises.append(
            {
                "promise_id": pid,
                "message_id": mid,
                "owner": owner,
                "counterparty": counterparty,
                "action": action,
                "due_raw": due_raw,
                "due_iso": due_iso,
                "source_span": span,
                "hedged": hedged,
                "status_final": status_final,
            }
        )
        return pid

    def add_event(mid: str, pid: str, event: str, new_due_iso: str | None = None):
        events.append(
            {
                "message_id": mid,
                "promise_id": pid,
                "event": event,
                "new_due_iso": new_due_iso,
            }
        )

    # =========================================================================
    # SCENARIO S01 (DEV): Client Presentation & Report Delivery (27 messages)
    # =========================================================================
    # WhatsApp Group (13)
    add_msg("wa_g_001", "S01", "whatsapp_group", "core_team", "Priya", ["Rahul", "Amit", "Neha"], iso(2026, 12, 1, 10, 5), "Morning team! Riya ko Friday demo ke liye updated deck aur metrics chahiye.")
    m = add_msg("wa_g_002", "S01", "whatsapp_group", "core_team", "Rahul", ["Priya", "Amit", "Neha"], iso(2026, 12, 1, 10, 7), "Haan Priya, latency numbers aaj shaam tak nikal ke bhejta hoon.")
    p01 = add_promise(m, "Rahul", "Priya", "extract and send latency numbers", "aaj shaam tak", iso(2026, 12, 1, 18, 0), "latency numbers aaj shaam tak nikal ke bhejta hoon", False, "done")

    add_msg("wa_g_003", "S01", "whatsapp_group", "core_team", "Amit", ["Priya", "Rahul", "Neha"], iso(2026, 12, 1, 10, 9), "Someone should update the architecture slide too, purana diagram hai.")
    m = add_msg("wa_g_004", "S01", "whatsapp_group", "core_team", "Karan", ["Priya", "Rahul", "Amit"], iso(2026, 12, 1, 10, 12), "Main kar deta hu, new diagram kal subah tak Figma pe upload ho jayega meri taraf se.")
    p02 = add_promise(m, "Karan", "Priya", "upload the new architecture diagram on Figma", "kal subah tak", iso(2026, 12, 2, 9, 0), "new diagram kal subah tak Figma pe upload ho jayega meri taraf se", False, "done")

    add_msg("wa_g_005", "S01", "whatsapp_group", "core_team", "Neha", ["Priya", "Rahul"], iso(2026, 12, 1, 10, 15), "Rahul kal jo benchmark run kiya tha uska CSV share kiya kya?")
    add_msg("wa_g_006", "S01", "whatsapp_group", "core_team", "Rahul", ["Neha", "Priya"], iso(2026, 12, 1, 10, 16), "Haan kal bhej diya tha drive pe, check kar ek baar.")
    m = add_msg("wa_g_007", "S01", "whatsapp_group", "core_team", "Priya", ["Rahul", "Amit", "Karan"], iso(2026, 12, 1, 17, 45), "Guys Riya ko agenda mail aaj raat tak chala jayega from my side.")
    p03 = add_promise(m, "Priya", "Riya", "send the meeting agenda email to Riya", "aaj raat tak", iso(2026, 12, 1, 21, 0), "Riya ko agenda mail aaj raat tak chala jayega from my side", False, "done")

    # Status update ("10 min mein mail kar raha hu"), NOT completion evidence yet
    add_msg("wa_g_008", "S01", "whatsapp_group", "core_team", "Rahul", ["Priya"], iso(2026, 12, 1, 17, 50), "Latency numbers ready hain, abhi 10 min mein mail kar raha hu.")
    # Hard case: Uncertainty / speculation ("shayad"), NOT a promise
    add_msg("wa_g_008b", "S01", "whatsapp_group", "core_team", "Neha", ["Priya", "Rahul"], iso(2026, 12, 1, 17, 52), "Shayad main bhi ek comparison chart bana du agar time mila toh, abhi confirm nahi.")

    add_msg("wa_g_009", "S01", "whatsapp_group", "core_team", "Karan", ["Priya", "Amit"], iso(2026, 12, 2, 8, 50), "Architecture diagram updated on Figma, link pinned.")
    add_event("wa_g_009", p02, "done")

    m = add_msg("wa_g_010", "S01", "whatsapp_group", "core_team", "Amit", ["Priya"], iso(2026, 12, 2, 11, 0), "Priya, case study slide ke liye try karunga aaj EOD tak draft dene ka.")
    p04 = add_promise(m, "Amit", "Priya", "provide a draft for the case study slide", "aaj EOD tak", iso(2026, 12, 2, 18, 0), "try karunga aaj EOD tak draft dene ka", True, "done")

    m = add_msg("wa_g_011", "S01", "whatsapp_group", "core_team", "Amit", ["Priya"], iso(2026, 12, 2, 17, 30), "Sorry Priya, aaj nahi ho payega, kal subah tak pakka bhej dunga case study slide.")
    add_event(m, p04, "rescheduled", iso(2026, 12, 3, 9, 0))

    add_msg("wa_g_012", "S01", "whatsapp_group", "core_team", "Priya", ["Amit"], iso(2026, 12, 2, 17, 35), "Cool, kal 9 baje tak de dena.")

    # WhatsApp 1:1 (7)
    add_msg("wa_1_001", "S01", "whatsapp_1on1", "priya_rahul", "Priya", ["Rahul"], iso(2026, 12, 2, 14, 10), "Rahul, cost breakdown sheet bhi Riya maang rahi hai.")
    m = add_msg("wa_1_002", "S01", "whatsapp_1on1", "priya_rahul", "Rahul", ["Priya"], iso(2026, 12, 2, 14, 12), "AWS cost sheet parso tak bana ke share kardunga.")
    p05 = add_promise(m, "Rahul", "Priya", "prepare and share the AWS cost sheet", "parso tak", iso(2026, 12, 4, 18, 0), "AWS cost sheet parso tak bana ke share kardunga", False, "cancelled")

    add_msg("wa_1_003", "S01", "whatsapp_1on1", "priya_rahul", "Priya", ["Rahul"], iso(2026, 12, 3, 11, 0), "Hey, AWS cost sheet skip kar de, Riya said finance team handles that directly.")
    add_event("wa_1_003", p05, "cancelled")

    m = add_msg("wa_1_004", "S01", "whatsapp_1on1", "priya_rahul", "Rahul", ["Priya"], iso(2026, 12, 3, 11, 5), "Accha badhiya! Phir final deck kal subah tak compile karke mail pe dalta hoon.")
    p06 = add_promise(m, "Rahul", "Priya", "compile and send the final presentation deck", "kal subah tak", iso(2026, 12, 4, 9, 0), "final deck kal subah tak compile karke mail pe dalta hoon", False, "done")

    add_msg("wa_1_005", "S01", "whatsapp_1on1", "priya_amit", "Priya", ["Amit"], iso(2026, 12, 3, 9, 15), "Amit case study slide mila nahi abhi tak?")
    add_msg("wa_1_006", "S01", "whatsapp_1on1", "priya_amit", "Amit", ["Priya"], iso(2026, 12, 3, 9, 18), "Just uploaded to shared folder, check karo.")
    add_event("wa_1_006", p04, "done")
    add_msg("wa_1_007", "S01", "whatsapp_1on1", "priya_amit", "Priya", ["Amit"], iso(2026, 12, 3, 9, 20), "Got it, looks clean 👍")

    # Email (7)
    m = add_msg("em_000", "S01", "email", "latency_metrics", "Rahul", ["Priya"], iso(2026, 12, 1, 17, 58), "Subject: Staging Latency Numbers\n\nHi Priya, attached is the latency benchmark summary CSV.", ["latency_numbers_dec1.csv"])
    add_event(m, p01, "done")

    m = add_msg("em_001", "S01", "email", "riya_demo_agenda", "Priya", ["Riya", "Rahul"], iso(2026, 12, 1, 20, 40), "Subject: Friday Demo Agenda\n\nHi Riya, sharing the proposed agenda for Friday's walkthrough.", ["demo_agenda.pdf"])
    add_event(m, p03, "done")

    add_msg("em_002", "S01", "email", "riya_demo_agenda", "Riya", ["Priya", "Rahul"], iso(2026, 12, 2, 10, 15), "Thanks Priya! Can you also include Q4 SLA numbers in the deck?\n\n> On Tue, Dec 1, Priya wrote: sharing the proposed agenda...")
    m = add_msg("em_003", "S01", "email", "riya_demo_agenda", "Priya", ["Riya", "Rahul"], iso(2026, 12, 2, 10, 30), "Sure Riya, I'll make sure Rahul adds the Q4 SLA table before Thursday EOD.")
    p07 = add_promise(m, "Priya", "Riya", "ensure Rahul adds the Q4 SLA table to the deck", "before Thursday EOD", iso(2026, 12, 3, 18, 0), "I'll make sure Rahul adds the Q4 SLA table before Thursday EOD", False, "done")

    m = add_msg("em_004", "S01", "email", "riya_demo_agenda", "Rahul", ["Priya", "Riya"], iso(2026, 12, 3, 17, 10), "Hi Riya, added the Q4 SLA metrics to the master deck.", ["sla_metrics_q4.xlsx"])
    add_event(m, p07, "done")

    m = add_msg("em_005", "S01", "email", "final_deck_delivery", "Rahul", ["Priya"], iso(2026, 12, 4, 8, 45), "Subject: Final Client Deck\n\nHi Priya, please find the compiled presentation attached.", ["client_deck_v3.pdf"])
    add_event(m, p06, "done")

    add_msg("em_006", "S01", "email", "final_deck_delivery", "Priya", ["Rahul", "Riya"], iso(2026, 12, 4, 9, 5), "Forwarding the final deck to Riya ahead of our 11 AM call.", ["client_deck_v3.pdf"])

    # =========================================================================
    # SCENARIO S02 (DEV): Backend API Development (26 messages)
    # =========================================================================
    # WhatsApp Group (11)
    add_msg("wa_g_013", "S02", "whatsapp_group", "backend_sync", "Priya", ["Rahul", "Amit", "Neha"], iso(2026, 12, 2, 12, 0), "Auth token refresh endpoint kab tak live hoga staging pe?")
    m = add_msg("wa_g_014", "S02", "whatsapp_group", "backend_sync", "Rahul", ["Priya", "Amit", "Neha"], iso(2026, 12, 2, 12, 3), "PR raise ho jayega in 2 hours.")
    p08 = add_promise(m, "Rahul", "Priya", "raise a pull request for the auth token refresh endpoint", "in 2 hours", iso(2026, 12, 2, 14, 3), "PR raise ho jayega in 2 hours", False, "done")

    add_msg("wa_g_015", "S02", "whatsapp_group", "backend_sync", "Amit", ["Rahul"], iso(2026, 12, 2, 12, 5), "Bhai rate-limit headers bhi add kar dena response mein, frontend ko chahiye.")
    m = add_msg("wa_g_016", "S02", "whatsapp_group", "backend_sync", "Rahul", ["Amit"], iso(2026, 12, 2, 12, 6), "Done scene, rate-limit headers bhi daal dunga usi PR mein.")
    p09 = add_promise(m, "Rahul", "Amit", "include rate-limit headers in the API response", None, None, "rate-limit headers bhi daal dunga usi PR mein", False, "done")

    # Hard case: Sarcasm #1
    add_msg("wa_g_017", "S02", "whatsapp_group", "backend_sync", "Neha", ["Rahul", "Amit"], iso(2026, 12, 2, 12, 10), "Haan haan, bina test cases ke hi merge kar do, production mein dekh lenge 🙄")
    add_msg("wa_g_018", "S02", "whatsapp_group", "backend_sync", "Rahul", ["Neha", "Amit"], iso(2026, 12, 2, 13, 55), "PR #142 raised with rate-limit headers and unit tests. Staging deployed.")
    add_event("wa_g_018", p08, "done")
    add_event("wa_g_018", p09, "done")

    m = add_msg("wa_g_019", "S02", "whatsapp_group", "backend_sync", "Amit", ["Rahul", "Neha"], iso(2026, 12, 2, 14, 20), "Frontend auth interceptor kal shaam tak integrate kar lunga.")
    p10 = add_promise(m, "Amit", "Rahul", "integrate the frontend auth interceptor", "kal shaam tak", iso(2026, 12, 3, 18, 0), "Frontend auth interceptor kal shaam tak integrate kar lunga", False, "done")

    # Hard case: Restated promise #1 (maps to p10, NOT a new promise)
    add_msg("wa_g_020", "S02", "whatsapp_group", "backend_sync", "Amit", ["Priya", "Rahul"], iso(2026, 12, 2, 18, 30), "Priya jaise pehle bola tha, auth interceptor kal shaam tak ho jayega.")
    add_msg("wa_g_021", "S02", "whatsapp_group", "backend_sync", "Neha", ["Amit"], iso(2026, 12, 3, 16, 40), "Amit interceptor ho gaya kya? QA start karni hai.")
    add_msg("wa_g_022", "S02", "whatsapp_group", "backend_sync", "Amit", ["Neha", "Rahul"], iso(2026, 12, 3, 16, 45), "Haan ho gaya, staging pe push kar diya hai.")
    add_event("wa_g_022", p10, "done")

    # WhatsApp 1:1 (9)
    add_msg("wa_1_008", "S02", "whatsapp_1on1", "rahul_neha", "Neha", ["Rahul"], iso(2026, 12, 3, 11, 20), "Rahul, Postman collection update kar de please, purane endpoints 404 de rahe.")
    m = add_msg("wa_1_009", "S02", "whatsapp_1on1", "rahul_neha", "Rahul", ["Neha"], iso(2026, 12, 3, 11, 24), "Dekhta hu, aaj raat tak updated Postman JSON bhej dunga.")
    p11 = add_promise(m, "Rahul", "Neha", "send the updated Postman collection JSON", "aaj raat tak", iso(2026, 12, 3, 21, 0), "Dekhta hu, aaj raat tak updated Postman JSON bhej dunga", True, "done")

    add_msg("wa_1_010", "S02", "whatsapp_1on1", "rahul_neha", "Neha", ["Rahul"], iso(2026, 12, 3, 11, 26), "Thanks! Aur webhook retry logic ka kya status hai?")
    add_msg("wa_1_011", "S02", "whatsapp_1on1", "rahul_neha", "Rahul", ["Neha"], iso(2026, 12, 3, 11, 28), "Amit will handle the webhook consumer side, main sirf payload bhej raha.")
    add_msg("wa_1_012", "S02", "whatsapp_1on1", "rahul_neha", "Neha", ["Rahul"], iso(2026, 12, 3, 11, 30), "Okay got it.")
    # Pure reactive acknowledgment (no new promise or duplicate closing)
    add_msg("wa_1_013", "S02", "whatsapp_1on1", "rahul_neha", "Neha", ["Rahul"], iso(2026, 12, 3, 20, 45), "Mail mil gaya, collection clean lag raha hai 👍")
    add_msg("wa_1_014", "S02", "whatsapp_1on1", "amit_rahul", "Amit", ["Rahul"], iso(2026, 12, 4, 10, 0), "Bhai DB migration script run karne se pehle ping karna.")
    m = add_msg("wa_1_015", "S02", "whatsapp_1on1", "amit_rahul", "Rahul", ["Amit"], iso(2026, 12, 4, 10, 2), "Haan pakka, ping kar dunga.")
    p12 = add_promise(m, "Rahul", "Amit", "ping Amit before running the DB migration script", None, None, "pakka, ping kar dunga", False, "pending")
    add_msg("wa_1_016", "S02", "whatsapp_1on1", "amit_rahul", "Amit", ["Rahul"], iso(2026, 12, 4, 10, 4), "Thanks bro.")

    # Email (6)
    m = add_msg("em_007", "S02", "email", "postman_spec", "Rahul", ["Neha"], iso(2026, 12, 3, 20, 38), "Subject: Updated Postman Collection v2.4\n\nHi Neha, attached is the latest Postman collection with auth refresh endpoints.", ["ora_api_v2.4.postman_collection.json"])
    add_event(m, p11, "done")

    add_msg("em_008", "S02", "email", "postman_spec", "Neha", ["Rahul", "Priya"], iso(2026, 12, 4, 9, 30), "Imported and verified all 14 routes. Smoke tests passing.")
    add_msg("em_009", "S02", "email", "security_audit", "Riya", ["Priya", "Rahul"], iso(2026, 12, 4, 11, 15), "Hi team, our security team needs the OAuth token expiry policy documented.")
    m = add_msg("em_010", "S02", "email", "security_audit", "Rahul", ["Riya", "Priya"], iso(2026, 12, 4, 11, 30), "Hi Riya, I will share the OAuth token lifecycle document by next Monday.")
    p13 = add_promise(m, "Rahul", "Riya", "share the OAuth token lifecycle document", "by next Monday", iso(2026, 12, 7, 18, 0), "I will share the OAuth token lifecycle document by next Monday", False, "pending")

    add_msg("em_011", "S02", "email", "security_audit", "Priya", ["Riya", "Rahul"], iso(2026, 12, 4, 11, 45), "Thanks Rahul. Riya, let us know if your team needs anything else for compliance.")
    add_msg("em_012", "S02", "email", "security_audit", "Riya", ["Priya"], iso(2026, 12, 4, 12, 0), "Nothing else for now, have a good weekend!")

    # =========================================================================
    # SCENARIO S09 (DEV): Internal Sprint Planning Call Transcript (12 turns, 5m 20s)
    # =========================================================================
    dev_call_base = datetime(2026, 12, 2, 16, 0, 0, tzinfo=IST)
    dev_call_turns = [
        (0, "Priya", ["Rahul", "Amit", "Neha"], "Hey team, quick check-in on the sprint backlog and staging alerts."),
        (28, "Rahul", ["Priya", "Amit", "Neha"], "Haan Priya, I noticed Redis memory spikes during batch ingestion this morning."),
        (56, "Priya", ["Rahul", "Amit", "Neha"], "Can someone investigate the Redis key TTL settings before tomorrow's load run?"),
        (84, "Rahul", ["Priya", "Amit", "Neha"], "Uh haan aaj shaam tak Redis TTL config audit karke fix push ho jayega"),
        (114, "Amit", ["Priya", "Rahul", "Neha"], "Also, the staging error boundary page still shows raw stack traces when 500 occurs."),
        (145, "Priya", ["Rahul", "Amit", "Neha"], "Good catch, let's make sure users see a clean fallback screen."),
        (175, "Amit", ["Priya", "Rahul", "Neha"], "Custom 500 fallback component kal subah tak merge karta hoon main"),
        (206, "Neha", ["Priya", "Rahul", "Amit"], "Main try karungi kal dopahar tak staging smoke checklist update karne ka."),
        (238, "Priya", ["Rahul", "Amit", "Neha"], "Awesome. What about the old feature flag cleanup we discussed yesterday?"),
        (268, "Rahul", ["Priya", "Amit", "Neha"], "Woh abhi hold pe rakhte hain, post-demo dekhenge."),
        (296, "Amit", ["Priya", "Rahul", "Neha"], "Sounds good to me."),
        (320, "Priya", ["Rahul", "Amit", "Neha"], "Thanks everyone, let's jump back to our tasks."),
    ]
    dev_call_ids = {}
    for idx, (offset_s, sender, recips, text) in enumerate(dev_call_turns, start=1):
        cid = f"call_dev_{idx:02d}"
        ts = (dev_call_base + timedelta(seconds=offset_s)).isoformat()
        add_msg(cid, "S09", "call", "sprint_checkin_dec2", sender, recips, ts, text)
        dev_call_ids[idx] = cid

    add_promise(dev_call_ids[4], "Rahul", "Priya", "audit Redis TTL config and push fix", "aaj shaam tak", iso(2026, 12, 2, 18, 0), "aaj shaam tak Redis TTL config audit karke fix push ho jayega", False, "pending")
    add_promise(dev_call_ids[7], "Amit", "Priya", "merge custom 500 fallback component", "kal subah tak", iso(2026, 12, 3, 9, 0), "Custom 500 fallback component kal subah tak merge karta hoon main", False, "pending")
    add_promise(dev_call_ids[8], "Neha", "Priya", "update staging smoke checklist", "kal dopahar tak", iso(2026, 12, 3, 14, 0), "try karungi kal dopahar tak staging smoke checklist update karne ka", True, "pending")

    # =========================================================================
    # SCENARIO S03 (TEST): UI Design & Feedback (20 messages)
    # =========================================================================
    # WhatsApp Group (10)
    add_msg("wa_g_023", "S03", "whatsapp_group", "design_ux", "Karan", ["Priya", "Amit", "Riya"], iso(2026, 12, 1, 15, 0), "Uploaded dark mode dashboard screens on Figma [image]")
    add_msg("wa_g_024", "S03", "whatsapp_group", "design_ux", "Amit", ["Karan", "Priya"], iso(2026, 12, 1, 15, 10), "Sidebar contrast thoda low lag raha hai mobile viewport mein.")
    m = add_msg("wa_g_025", "S03", "whatsapp_group", "design_ux", "Karan", ["Amit", "Priya"], iso(2026, 12, 1, 15, 14), "Good catch, contrast tokens aaj EOD tak fix kardunga bhai.")
    p_s03_1 = add_promise(m, "Karan", "Amit", "fix the sidebar contrast tokens", "aaj EOD tak", iso(2026, 12, 1, 18, 0), "contrast tokens aaj EOD tak fix kardunga bhai", False, "done")

    add_msg("wa_g_026", "S03", "whatsapp_group", "design_ux", "Priya", ["Karan", "Amit"], iso(2026, 12, 1, 15, 20), "We should really standardize the empty-state illustrations across all modules.")
    add_msg("wa_g_027", "S03", "whatsapp_group", "design_ux", "Karan", ["Amit", "Priya"], iso(2026, 12, 1, 17, 50), "Contrast tokens updated and published to library.")
    add_event("wa_g_027", p_s03_1, "done")

    # Devanagari + Hinglish mixed commitment
    m = add_msg("wa_g_028", "S03", "whatsapp_group", "design_ux", "Amit", ["Karan", "Priya"], iso(2026, 12, 2, 11, 10), "कल सुबह तक responsive grid की Tailwind classes implement हो जाएंगी.")
    p_s03_2 = add_promise(m, "Amit", "Priya", "implement responsive grid Tailwind classes", "कल सुबह तक", iso(2026, 12, 3, 9, 0), "कल सुबह तक responsive grid की Tailwind classes implement हो जाएंगी", False, "done")

    add_msg("wa_g_029", "S03", "whatsapp_group", "design_ux", "Karan", ["Amit"], iso(2026, 12, 2, 11, 15), "[voice note 0:24]")
    m = add_msg("wa_g_030", "S03", "whatsapp_group", "design_ux", "Amit", ["Karan"], iso(2026, 12, 2, 11, 18), "Haan samajh gaya, modal padding 24px hi rakhunga.")
    add_promise(m, "Amit", "Karan", "keep modal padding at 24px", None, None, "modal padding 24px hi rakhunga", False, "pending")

    add_msg("wa_g_031", "S03", "whatsapp_group", "design_ux", "Amit", ["Priya", "Karan"], iso(2026, 12, 3, 8, 55), "Responsive grid PR merged to dev.")
    add_event("wa_g_031", p_s03_2, "done")
    add_msg("wa_g_032", "S03", "whatsapp_group", "design_ux", "Priya", ["Amit", "Karan"], iso(2026, 12, 3, 9, 5), "Awesome, looks super crisp on iPad.")

    # WhatsApp 1:1 (6)
    add_msg("wa_1_017", "S03", "whatsapp_1on1", "karan_amit", "Amit", ["Karan"], iso(2026, 12, 3, 13, 0), "Karan, custom SVG icons export karke bhej de zip mein.")
    m = add_msg("wa_1_018", "S03", "whatsapp_1on1", "karan_amit", "Karan", ["Amit"], iso(2026, 12, 3, 13, 5), "Haan bhai, zip in 3 hours mail pe bhejta hoon.")
    p_s03_4 = add_promise(m, "Karan", "Amit", "email the exported custom SVG icons zip", "in 3 hours", iso(2026, 12, 3, 16, 5), "zip in 3 hours mail pe bhejta hoon", False, "done")

    add_msg("wa_1_019", "S03", "whatsapp_1on1", "karan_amit", "Amit", ["Karan"], iso(2026, 12, 3, 13, 7), "Aur loading skeleton animation ka Lottie file?")
    m = add_msg("wa_1_020", "S03", "whatsapp_1on1", "karan_amit", "Karan", ["Amit"], iso(2026, 12, 3, 13, 10), "I'll try to export the Lottie JSON tonight, thoda After Effects mein tweak baaki hai.")
    add_promise(m, "Karan", "Amit", "export the loading skeleton Lottie JSON", "tonight", iso(2026, 12, 3, 21, 0), "I'll try to export the Lottie JSON tonight", True, "pending")

    add_msg("wa_1_021", "S03", "whatsapp_1on1", "karan_amit", "Amit", ["Karan"], iso(2026, 12, 3, 13, 12), "No rush on Lottie, CSS pulse se kaam chal raha abhi.")
    add_msg("wa_1_022", "S03", "whatsapp_1on1", "karan_amit", "Amit", ["Karan"], iso(2026, 12, 3, 15, 55), "Icons sharp dikh rahe hain, thanks yaar!")

    # Email (4)
    m = add_msg("em_013", "S03", "email", "ui_assets_handoff", "Karan", ["Amit"], iso(2026, 12, 3, 15, 48), "Subject: Exported SVG Icon Pack\n\nHi Amit, attached is the optimized 24px SVG icon set.", ["ora_icons_24px.zip"])
    add_event(m, p_s03_4, "done")

    add_msg("em_014", "S03", "email", "ui_assets_handoff", "Riya", ["Priya", "Karan"], iso(2026, 12, 4, 14, 0), "Hi Priya, can we change the primary brand accent from indigo to teal?")
    m = add_msg("em_015", "S03", "email", "ui_assets_handoff", "Karan", ["Riya", "Priya"], iso(2026, 12, 4, 14, 20), "Hi Riya, I will share teal theme mockups by next Monday.")
    add_promise(m, "Karan", "Riya", "share teal theme mockups", "by next Monday", iso(2026, 12, 7, 18, 0), "I will share teal theme mockups by next Monday", False, "pending")

    m = add_msg("em_016", "S03", "email", "ui_assets_handoff", "Priya", ["Riya", "Karan"], iso(2026, 12, 4, 14, 25), "Sounds good, we will review them on Monday's sync.")
    add_promise(m, "Priya", "Riya", "review the teal theme mockups on Monday's sync", "Monday", iso(2026, 12, 7, 18, 0), "we will review them on Monday's sync", False, "pending")

    # =========================================================================
    # SCENARIO S04 (TEST): Bug Fixing & QA Testing (23 messages)
    # =========================================================================
    # WhatsApp Group (13)
    add_msg("wa_g_033", "S04", "whatsapp_group", "qa_bugs", "Neha", ["Rahul", "Amit", "Priya"], iso(2026, 12, 2, 16, 0), "Bug #88: Safari pe CSV export blank download ho raha hai.")
    m = add_msg("wa_g_034", "S04", "whatsapp_group", "qa_bugs", "Amit", ["Neha", "Priya"], iso(2026, 12, 2, 16, 4), "Blob MIME type issue hoga, fix aaj raat tak push hota hai staging pe.")
    p_s04_1 = add_promise(m, "Amit", "Neha", "push fix for Safari CSV export bug", "aaj raat tak", iso(2026, 12, 2, 21, 0), "fix aaj raat tak push hota hai staging pe", False, "done")

    add_msg("wa_g_035", "S04", "whatsapp_group", "qa_bugs", "Neha", ["Rahul", "Priya"], iso(2026, 12, 2, 16, 8), "Aur Bug #91: bulk upload mein 500+ rows pe timeout aa raha.")
    m = add_msg("wa_g_036", "S04", "whatsapp_group", "qa_bugs", "Rahul", ["Neha", "Priya"], iso(2026, 12, 2, 16, 12), "Chunked batching laga ke kal shaam tak resolve karta hu.")
    p_s04_2 = add_promise(m, "Rahul", "Neha", "resolve bulk upload timeout using chunked batching", "kal shaam tak", iso(2026, 12, 3, 18, 0), "Chunked batching laga ke kal shaam tak resolve karta hu", False, "done")

    add_msg("wa_g_037", "S04", "whatsapp_group", "qa_bugs", "Amit", ["Neha"], iso(2026, 12, 2, 20, 45), "Bug #88 fixed and deployed on QA environment.")
    add_event("wa_g_037", p_s04_1, "done")

    add_msg("wa_g_038", "S04", "whatsapp_group", "qa_bugs", "Neha", ["Amit"], iso(2026, 12, 3, 10, 10), "Verified Bug #88 on Safari, working fine now.")
    # Hard case: Uncertainty / speculation ("might"), NOT a promise
    add_msg("wa_g_038b", "S04", "whatsapp_group", "qa_bugs", "Amit", ["Neha", "Rahul"], iso(2026, 12, 3, 10, 15), "I might refactor the CSV parser next week if we see any memory leaks, let's see.")

    m = add_msg("wa_g_039", "S04", "whatsapp_group", "qa_bugs", "Rahul", ["Neha", "Priya"], iso(2026, 12, 3, 17, 40), "Neha, Bug #91 aaj nahi ho payega, Friday subah tak test build de dunga.")
    add_event(m, p_s04_2, "rescheduled", iso(2026, 12, 4, 9, 0))

    m = add_msg("wa_g_040", "S04", "whatsapp_group", "qa_bugs", "Neha", ["Rahul"], iso(2026, 12, 3, 17, 45), "Thik hai, kal subah regression suite run kar lungi.")
    add_promise(m, "Neha", "Rahul", "run the regression suite", "kal subah", iso(2026, 12, 4, 9, 0), "kal subah regression suite run kar lungi", False, "pending")

    m = add_msg("wa_g_041", "S04", "whatsapp_group", "qa_bugs", "Neha", ["Priya", "Rahul"], iso(2026, 12, 3, 17, 46), "Full QA sign-off report kal EOD tak aapke inbox mein hogi Priya.")
    p_s04_4 = add_promise(m, "Neha", "Priya", "send the full QA sign-off report", "kal EOD tak", iso(2026, 12, 4, 18, 0), "Full QA sign-off report kal EOD tak aapke inbox mein hogi Priya", False, "done")

    add_msg("wa_g_042", "S04", "whatsapp_group", "qa_bugs", "Rahul", ["Neha"], iso(2026, 12, 4, 8, 50), "Bug #91 fix deployed on QA, 2000 rows tested without timeout.")
    add_event("wa_g_042", p_s04_2, "done")

    add_msg("wa_g_043", "S04", "whatsapp_group", "qa_bugs", "Priya", ["Neha", "Rahul"], iso(2026, 12, 4, 9, 10), "Great work both of you!")
    add_msg("wa_g_044", "S04", "whatsapp_group", "qa_bugs", "Priya", ["Neha"], iso(2026, 12, 4, 17, 35), "Awesome Neha, checking the email now.")

    # WhatsApp 1:1 (6)
    add_msg("wa_1_023", "S04", "whatsapp_1on1", "neha_priya", "Priya", ["Neha"], iso(2026, 12, 3, 14, 0), "Neha, load testing script bhi chalani hai kya release se pehle?")
    m = add_msg("wa_1_024", "S04", "whatsapp_1on1", "neha_priya", "Neha", ["Priya"], iso(2026, 12, 3, 14, 4), "Dekhti hu, agar time mila toh kal dopahar tak k6 script run kar lungi.")
    p_s04_5 = add_promise(m, "Neha", "Priya", "run the k6 load testing script", "kal dopahar tak", iso(2026, 12, 4, 14, 0), "Dekhti hu, agar time mila toh kal dopahar tak k6 script run kar lungi", True, "cancelled")

    add_msg("wa_1_025", "S04", "whatsapp_1on1", "neha_priya", "Priya", ["Neha"], iso(2026, 12, 4, 11, 0), "Neha load test abhi rehne de, infra team next sprint mein karegi.")
    add_event("wa_1_025", p_s04_5, "cancelled")

    add_msg("wa_1_026", "S04", "whatsapp_1on1", "neha_priya", "Neha", ["Priya"], iso(2026, 12, 4, 11, 2), "Okay, phir sirf functional regression pe focus karti hu.")
    add_msg("wa_1_027", "S04", "whatsapp_1on1", "neha_amit", "Amit", ["Neha"], iso(2026, 12, 4, 15, 0), "Mobile menu flicker ka video bhej sakti ho?")
    m = add_msg("wa_1_028", "S04", "whatsapp_1on1", "neha_amit", "Neha", ["Amit"], iso(2026, 12, 4, 15, 3), "Abhi 10 min mein screen recording bhejti hu.")
    p_s04_6 = add_promise(m, "Neha", "Amit", "send screen recording of mobile menu flicker", "10 min mein", iso(2026, 12, 4, 15, 13), "Abhi 10 min mein screen recording bhejti hu", False, "done")

    # Email (4)
    m = add_msg("em_017", "S04", "email", "qa_signoff_v1", "Neha", ["Priya", "Rahul", "Amit"], iso(2026, 12, 4, 17, 28), "Subject: Release v1.4 QA Sign-off\n\nHi all, all P0/P1 bugs are closed. Sign-off report attached.", ["qa_signoff_v1.4.pdf"])
    add_event(m, p_s04_4, "done")

    add_msg("em_018", "S04", "email", "qa_signoff_v1", "Priya", ["Neha", "Rahul", "Amit"], iso(2026, 12, 4, 17, 40), "Received with thanks! We are green for staging freeze.")
    m = add_msg("em_019", "S04", "email", "mobile_bug_clip", "Neha", ["Amit"], iso(2026, 12, 4, 15, 11), "Subject: Safari Mobile Menu Flicker Clip\n\nAttaching the screen recording as discussed.", ["safari_menu_flicker.mp4"])
    add_event(m, p_s04_6, "done")

    m = add_msg("em_020", "S04", "email", "mobile_bug_clip", "Amit", ["Neha"], iso(2026, 12, 4, 15, 25), "Got it, reproduces cleanly. Will patch in v1.4.1.")
    add_promise(m, "Amit", "Neha", "patch the mobile menu flicker in v1.4.1", None, None, "Will patch in v1.4.1", False, "pending")

    # =========================================================================
    # SCENARIO S05 (TEST): Client Meeting & Follow-ups — CALL TRANSCRIPT (50 turns)
    # Duration: 00:00 to 09:45 (585 seconds > 5 mins), ~865 words
    # =========================================================================
    call_base = datetime(2026, 12, 4, 11, 0, 0, tzinfo=IST)
    call_turns = [
        (0, "Priya", ["Riya", "Rahul", "Amit", "Karan", "Neha"], "Good morning everyone, thanks for joining on time. Riya, we have the full demo deck and staging environment ready to walk through today."),
        (14, "Riya", ["Priya", "Rahul", "Amit", "Karan", "Neha"], "Morning Priya! Excited to see the updates. Before we dive into the slides, can we quickly align on the December rollout milestones and pending action items?"),
        (28, "Priya", ["Riya", "Rahul", "Amit", "Karan", "Neha"], "Absolutely. Let's do a quick round-robin on deliverables first so nothing slips through the cracks."),
        (40, "Riya", ["Priya", "Rahul", "Amit", "Karan", "Neha"], "Great. From our side, our legal team reviewed the data processing addendum yesterday, and I will send the signed DPA countersigned copy by today EOD."),
        (55, "Priya", ["Riya", "Rahul", "Amit", "Karan", "Neha"], "That is super helpful Riya, thank you. Rahul, how is the production database migration and webhook throughput looking on our side?"),
        (68, "Rahul", ["Priya", "Riya", "Amit", "Karan", "Neha"], "Backend services are completely stable on staging. As I mentioned on WhatsApp earlier, I already shared the Q4 SLA numbers in the deck."),
        (82, "Riya", ["Priya", "Rahul", "Amit", "Karan", "Neha"], "Yes, I saw those numbers this morning, the p95 latency drop from 420 milliseconds to 165 milliseconds looks fantastic."),
        (96, "Rahul", ["Priya", "Riya", "Amit", "Karan", "Neha"], "um yeah one thing remaining on backend is the audit log export API aaj raat tak audit log endpoint ka documentation aur sample payload bhej dunga main"),
        (112, "Priya", ["Riya", "Rahul", "Amit", "Karan", "Neha"], "Noted. Riya, does your internal engineering team need sandbox API keys today or next week?"),
        (124, "Riya", ["Priya", "Rahul", "Amit", "Karan", "Neha"], "If we can get sandbox credentials before Monday afternoon, our integration lead can start testing webhooks right away."),
        (136, "Rahul", ["Priya", "Riya", "Amit", "Karan", "Neha"], "No problem at all, sandbox API keys kal subah tak generate karke email kar dunga."),
        # Fixed call_012: Amit is sender, NOT in recipients
        (149, "Amit", ["Priya", "Riya", "Rahul", "Karan", "Neha"], "And on the frontend dashboard, we noticed the CSV export button was behaving weirdly on older Safari versions, which we fixed yesterday."),
        (163, "Riya", ["Priya", "Rahul", "Amit", "Karan", "Neha"], "Oh nice! What about the custom role permissions screen? Last week we discussed adding a read-only auditor role for our finance team."),
        (178, "Amit", ["Priya", "Riya", "Rahul", "Karan", "Neha"], "uh right so UI components are ready parso tak read-only auditor role ka frontend flow complete ho jayega"),
        (192, "Karan", ["Priya", "Riya", "Rahul", "Amit", "Neha"], "Amit, just remember that the permission matrix tooltip copy still has placeholder text in two columns."),
        (204, "Amit", ["Priya", "Riya", "Rahul", "Karan", "Neha"], "Good point. Karan, can you drop the finalized tooltip copy in our design channel?"),
        (215, "Karan", ["Priya", "Riya", "Rahul", "Amit", "Neha"], "Haan final microcopy document aaj shaam tak share karta hoon"),
        (227, "Riya", ["Priya", "Rahul", "Amit", "Karan", "Neha"], "Also guys, someone should really check how the dashboard renders on ultra-wide 4K monitors, our VP uses a 34-inch display."),
        (241, "Priya", ["Riya", "Rahul", "Amit", "Karan", "Neha"], "Fair point, we will definitely keep wide-screen breakpoints in mind during final polish."),
        (253, "Neha", ["Priya", "Riya", "Rahul", "Amit", "Karan"], "From QA side, we ran regression across Chrome, Firefox, and Safari. All critical workflows passed."),
        (266, "Riya", ["Priya", "Rahul", "Amit", "Karan", "Neha"], "Do you have a summary of the load test concurrency limits? Our ops director asked about peak traffic handling."),
        (280, "Neha", ["Priya", "Riya", "Rahul", "Amit", "Karan"], "We tested up to five hundred concurrent requests per second without errors. I'll try to compile a neat benchmark summary sheet by Monday."),
        (295, "Priya", ["Riya", "Rahul", "Amit", "Karan", "Neha"], "Thanks Neha. Riya, shall we screen-share the live walkthrough now or do you want to cover training dates first?"),
        (308, "Riya", ["Priya", "Rahul", "Amit", "Karan", "Neha"], "Let's lock the onboarding training session date first. Our regional managers are free next Wednesday at 3 PM IST."),
        (322, "Priya", ["Riya", "Rahul", "Amit", "Karan", "Neha"], "Wednesday 3 PM works well for us calendar invite aur training deck aaj EOD tak bhej dungi"),
        (335, "Riya", ["Priya", "Rahul", "Amit", "Karan", "Neha"], "Perfect. Also, don't worry about the custom SSO SAML setup for phase one, our IT team said standard Google OAuth is enough for December."),
        (350, "Rahul", ["Priya", "Riya", "Amit", "Karan", "Neha"], "Oh awesome, that saves us at least three days of integration overhead."),
        (361, "Priya", ["Riya", "Rahul", "Amit", "Karan", "Neha"], "Agreed. Karan, since we are focusing on phase one polish, let's also make sure the onboarding welcome banner matches their brand guidelines."),
        (375, "Karan", ["Priya", "Riya", "Rahul", "Amit", "Neha"], "Bilkul welcome banner options kal dopahar tak Figma pe dalta hoon main"),
        (388, "Riya", ["Priya", "Rahul", "Amit", "Karan", "Neha"], "Wonderful! Let's jump into the live screen share now, Amit please go ahead whenever you're ready."),
        (398, "Amit", ["Priya", "Riya", "Rahul", "Karan", "Neha"], "Sharing my screen now, let me know once the analytics overview loads."),
        (405, "Riya", ["Priya", "Rahul", "Amit", "Karan", "Neha"], "Yes, loud and clear, I can see the live dashboard."),
        (414, "Amit", ["Priya", "Riya", "Rahul", "Karan", "Neha"], "So starting from the top left KPI cards, every metric updates in real time via server-sent events."),
        (425, "Riya", ["Priya", "Rahul", "Amit", "Karan", "Neha"], "The responsiveness is super snappy. Can users filter by custom date ranges and export directly to PDF?"),
        (436, "Amit", ["Priya", "Riya", "Rahul", "Karan", "Neha"], "Custom date ranges work out of the box, and PDF export uses our headless renderer."),
        (447, "Rahul", ["Priya", "Riya", "Amit", "Karan", "Neha"], "And every exported PDF automatically embeds the audit checksum in the footer."),
        (458, "Riya", ["Priya", "Rahul", "Amit", "Karan", "Neha"], "Our compliance officers are going to love that detail."),
        (468, "Neha", ["Priya", "Rahul", "Amit", "Karan", "Riya"], "We also added automated alerts if any scheduled report fails to deliver."),
        (479, "Priya", ["Riya", "Rahul", "Amit", "Karan", "Neha"], "Riya, any questions on the permissions tab before Amit moves to the billing view?"),
        (490, "Riya", ["Priya", "Rahul", "Amit", "Karan", "Neha"], "None at all, this is super intuitive."),
        (500, "Amit", ["Priya", "Riya", "Rahul", "Karan", "Neha"], "Great, switching over to the usage and billing breakdown tab now."),
        (512, "Riya", ["Priya", "Rahul", "Amit", "Karan", "Neha"], "Can we hide the internal cost column for non-admin workspace members?"),
        (523, "Amit", ["Priya", "Riya", "Rahul", "Karan", "Neha"], "haan aaj shaam tak role-based column visibility add ho jayegi"),
        # Hard case: Restated promise #2 on call (restates turn 8 promise p_call_2)
        (530, "Rahul", ["Priya", "Riya", "Amit", "Karan", "Neha"], "And Riya as I said earlier, I will send that audit log API spec tonight for sure."),
        (538, "Priya", ["Riya", "Rahul", "Amit", "Karan", "Neha"], "Awesome. That covers the full walkthrough cleanly, let's wrap up here."),
        (548, "Riya", ["Priya", "Rahul", "Amit", "Karan", "Neha"], "Thanks team, really impressed with the progress this week!"),
        (558, "Rahul", ["Priya", "Riya", "Amit", "Karan", "Neha"], "Thank you Riya, speak soon!"),
        (566, "Karan", ["Priya", "Riya", "Rahul", "Amit", "Neha"], "Thanks everyone, bye!"),
        (574, "Neha", ["Priya", "Riya", "Rahul", "Amit", "Karan"], "Bye Riya, have a great weekend."),
        (585, "Priya", ["Riya", "Rahul", "Amit", "Karan", "Neha"], "Thanks everyone, disconnecting now."),
    ]

    call_msg_ids = {}
    for idx, (offset_s, sender, recips, text) in enumerate(call_turns, start=1):
        cid = f"call_{idx:03d}"
        ts = (call_base + timedelta(seconds=offset_s)).isoformat()
        add_msg(cid, "S05", "call", "client_sync_dec4", sender, recips, ts, text)
        call_msg_ids[idx] = cid

    p_call_1 = add_promise(call_msg_ids[4], "Riya", "Priya", "send the countersigned DPA copy", "by today EOD", iso(2026, 12, 4, 18, 0), "I will send the signed DPA countersigned copy by today EOD", False, "done")
    p_call_2 = add_promise(call_msg_ids[8], "Rahul", "Riya", "send audit log endpoint documentation and sample payload", "aaj raat tak", iso(2026, 12, 4, 21, 0), "aaj raat tak audit log endpoint ka documentation aur sample payload bhej dunga main", False, "done")
    p_call_3 = add_promise(call_msg_ids[11], "Rahul", "Riya", "generate and email sandbox API keys", "kal subah tak", iso(2026, 12, 5, 9, 0), "sandbox API keys kal subah tak generate karke email kar dunga", False, "done")
    add_promise(call_msg_ids[14], "Amit", "Riya", "complete the read-only auditor role frontend flow", "parso tak", iso(2026, 12, 6, 18, 0), "parso tak read-only auditor role ka frontend flow complete ho jayega", False, "pending")
    p_call_5 = add_promise(call_msg_ids[17], "Karan", "Amit", "share the final tooltip microcopy document", "aaj shaam tak", iso(2026, 12, 4, 18, 0), "final microcopy document aaj shaam tak share karta hoon", False, "done")
    add_promise(call_msg_ids[22], "Neha", "Riya", "compile a benchmark summary sheet", "by Monday", iso(2026, 12, 7, 18, 0), "I'll try to compile a neat benchmark summary sheet by Monday", True, "pending")
    p_call_7 = add_promise(call_msg_ids[25], "Priya", "Riya", "send the calendar invite and training deck", "aaj EOD tak", iso(2026, 12, 4, 18, 0), "calendar invite aur training deck aaj EOD tak bhej dungi", False, "done")
    add_promise(call_msg_ids[29], "Karan", "Priya", "upload welcome banner options on Figma", "kal dopahar tak", iso(2026, 12, 5, 14, 0), "welcome banner options kal dopahar tak Figma pe dalta hoon main", False, "pending")
    p_call_9 = add_promise(call_msg_ids[43], "Amit", "Riya", "add role-based column visibility to billing view", "aaj shaam tak", iso(2026, 12, 4, 18, 0), "aaj shaam tak role-based column visibility add ho jayegi", False, "done")

    # =========================================================================
    # SCENARIO S06 (TEST): Deployment, Documentation & Cross-App Closings (23 messages)
    # =========================================================================
    m = add_msg("em_021", "S06", "email", "dpa_countersigned", "Riya", ["Priya"], iso(2026, 12, 4, 17, 15), "Subject: Countersigned DPA\n\nHi Priya, please find our signed DPA attached.", ["Ora_DPA_Signed.pdf"])
    add_event(m, p_call_1, "done")

    m = add_msg("em_022", "S06", "email", "training_invite", "Priya", ["Riya", "Rahul", "Amit"], iso(2026, 12, 4, 17, 45), "Subject: Onboarding Training Deck & Invite\n\nHi Riya, sent the calendar invite for Wednesday 3 PM and attached the training slides.", ["onboarding_training_v1.pdf"])
    add_event(m, p_call_7, "done")

    m = add_msg("em_023", "S06", "email", "audit_api_docs", "Rahul", ["Riya", "Priya"], iso(2026, 12, 4, 20, 30), "Subject: Audit Log Export API Spec & Sample Payload\n\nHi Riya, sharing the OpenAPI spec and JSON sample payload as discussed on our call.", ["audit_log_spec.yaml", "sample_payload.json"])
    add_event(m, p_call_2, "done")

    m = add_msg("em_024", "S06", "email", "sandbox_keys", "Rahul", ["Riya"], iso(2026, 12, 5, 8, 40), "Subject: Sandbox API Credentials\n\nHi Riya, your sandbox API keys are provisioned and attached in the encrypted archive.", ["sandbox_keys.zip"])
    add_event(m, p_call_3, "done")

    add_msg("em_025", "S06", "email", "sandbox_keys", "Riya", ["Rahul"], iso(2026, 12, 5, 9, 15), "Received and verified, our integration lead is testing now.")
    add_msg("em_026", "S06", "email", "release_notes", "Priya", ["Rahul", "Amit", "Neha"], iso(2026, 12, 5, 10, 0), "Team, client release notes bhi publish karni hain Monday deployment se pehle.")
    m = add_msg("em_027", "S06", "email", "release_notes", "Neha", ["Priya", "Rahul", "Amit"], iso(2026, 12, 5, 10, 20), "I will draft the v1.4 release notes and share for review by tomorrow evening.")
    p_s06_1 = add_promise(m, "Neha", "Priya", "draft and share v1.4 release notes for review", "by tomorrow evening", iso(2026, 12, 6, 18, 0), "I will draft the v1.4 release notes and share for review by tomorrow evening", False, "done")

    m = add_msg("em_028", "S06", "email", "release_notes", "Neha", ["Priya", "Rahul", "Amit"], iso(2026, 12, 6, 17, 10), "Subject: Draft v1.4 Release Notes\n\nHi all, attached is the draft release notes document.", ["release_notes_v1.4_draft.docx"])
    add_event(m, p_s06_1, "done")

    add_msg("em_029", "S06", "email", "infra_checklist", "Rahul", ["Priya"], iso(2026, 12, 5, 11, 0), "Priya, SSL certificate auto-renewal verified on prod load balancer.")
    add_msg("em_030", "S06", "email", "infra_checklist", "Priya", ["Rahul"], iso(2026, 12, 5, 11, 10), "Perfect, thanks for confirming.")

    # WhatsApp Group (7)
    m = add_msg("wa_g_045", "S06", "whatsapp_group", "core_team", "Karan", ["Amit", "Priya"], iso(2026, 12, 4, 17, 50), "Tooltip microcopy doc shared on Notion, link pinned in channel.")
    add_event(m, p_call_5, "done")

    m = add_msg("wa_g_046", "S06", "whatsapp_group", "core_team", "Amit", ["Priya", "Riya"], iso(2026, 12, 4, 17, 55), "Role-based billing column visibility PR merged and deployed.")
    add_event(m, p_call_9, "done")

    add_msg("wa_g_047", "S06", "whatsapp_group", "core_team", "Priya", ["Rahul", "Amit", "Neha"], iso(2026, 12, 5, 12, 0), "Monday subah 8 baje prod deployment window book kiya hai.")
    m = add_msg("wa_g_048", "S06", "whatsapp_group", "core_team", "Rahul", ["Priya", "Amit", "Neha"], iso(2026, 12, 5, 12, 5), "Deployment runbook aur rollback script Sunday raat tak ready mil jayega ops repo mein.")
    p_s06_2 = add_promise(m, "Rahul", "Priya", "prepare deployment runbook and rollback script", "Sunday raat tak", iso(2026, 12, 6, 21, 0), "Deployment runbook aur rollback script Sunday raat tak ready mil jayega ops repo mein", False, "done")

    # Hard case: Sarcasm #2
    add_msg("wa_g_049", "S06", "whatsapp_group", "core_team", "Amit", ["Rahul", "Priya"], iso(2026, 12, 5, 12, 8), "Haan haan, main hi poora prod server deploy karunga akele 🙄")
    # Hard case: Restated promise #3 (restates p_s06_2)
    add_msg("wa_g_049b", "S06", "whatsapp_group", "core_team", "Rahul", ["Priya", "Amit"], iso(2026, 12, 6, 14, 0), "Priya as I mentioned yesterday, runbook Sunday raat tak push kar dunga.")
    add_msg("wa_g_050", "S06", "whatsapp_group", "core_team", "Rahul", ["Priya", "Amit"], iso(2026, 12, 6, 20, 15), "Deployment runbook and rollback scripts tested and committed to ops repo.")
    add_event("wa_g_050", p_s06_2, "done")

    # WhatsApp 1:1 (6)
    add_msg("wa_1_029", "S06", "whatsapp_1on1", "priya_rahul", "Priya", ["Rahul"], iso(2026, 12, 5, 15, 0), "Rahul, Redis cache eviction policy check kar liya?")
    m = add_msg("wa_1_030", "S06", "whatsapp_1on1", "priya_rahul", "Rahul", ["Priya"], iso(2026, 12, 5, 15, 4), "Abhi 1 hour mein prod config verify karke batata hu.")
    p_s06_3 = add_promise(m, "Rahul", "Priya", "verify Redis cache eviction prod config", "1 hour mein", iso(2026, 12, 5, 16, 4), "1 hour mein prod config verify karke batata hu", False, "done")

    add_msg("wa_1_031", "S06", "whatsapp_1on1", "priya_rahul", "Rahul", ["Priya"], iso(2026, 12, 5, 15, 50), "Checked, LRU policy set properly with 4GB cap.")
    add_event("wa_1_031", p_s06_3, "done")

    add_msg("wa_1_032", "S06", "whatsapp_1on1", "priya_karan", "Priya", ["Karan"], iso(2026, 12, 5, 16, 0), "Karan, App Store screenshot banners bhi update karne hain kya?")
    m = add_msg("wa_1_033", "S06", "whatsapp_1on1", "priya_karan", "Karan", ["Priya"], iso(2026, 12, 5, 16, 6), "Try karunga next Monday tak naye screenshots export karne ka.")
    add_promise(m, "Karan", "Priya", "export new App Store screenshot banners", "next Monday tak", iso(2026, 12, 7, 18, 0), "Try karunga next Monday tak naye screenshots export karne ka", True, "pending")
    add_msg("wa_1_034", "S06", "whatsapp_1on1", "priya_karan", "Priya", ["Karan"], iso(2026, 12, 5, 16, 10), "No hurry, post-launch bhi chalega.")

    # =========================================================================
    # SCENARIO S07 (TEST): Personal Commitments & Team Reminders (19 messages)
    # =========================================================================
    # WhatsApp Group (11)
    add_msg("wa_g_051", "S07", "whatsapp_group", "casual_hangout", "Amit", ["Rahul", "Karan", "Neha"], iso(2026, 12, 3, 19, 0), "Guys Saturday evening turf football ka plan banayein kya?")
    m = add_msg("wa_g_052", "S07", "whatsapp_group", "casual_hangout", "Rahul", ["Amit", "Karan", "Neha"], iso(2026, 12, 3, 19, 4), "In! Andheri turf slot kal subah tak book ho jayega.")
    p_s07_1 = add_promise(m, "Rahul", "Amit", "book the Andheri turf football slot", "kal subah tak", iso(2026, 12, 4, 9, 0), "Andheri turf slot kal subah tak book ho jayega", False, "done")

    m = add_msg("wa_g_053", "S07", "whatsapp_group", "casual_hangout", "Karan", ["Amit", "Rahul", "Neha"], iso(2026, 12, 3, 19, 7), "Main bhi aaunga, extra bibs le aaunga.")
    add_promise(m, "Karan", "Amit", "attend turf football on Saturday", None, None, "Main bhi aaunga", False, "pending")
    add_promise(m, "Karan", "Amit", "bring extra bibs for turf football", None, None, "extra bibs le aaunga", False, "pending")

    m = add_msg("wa_g_054", "S07", "whatsapp_group", "casual_hangout", "Neha", ["Amit", "Rahul", "Karan"], iso(2026, 12, 3, 19, 10), "Energy drinks aur water bottles Saturday ko meri taraf se.")
    p_s07_4 = add_promise(m, "Neha", "Amit", "bring energy drinks and water bottles on Saturday", "Saturday ko", iso(2026, 12, 5, 18, 0), "Energy drinks aur water bottles Saturday ko meri taraf se", False, "done")

    # Hard case: Uncertainty / speculation ("shayad"), NOT a promise
    add_msg("wa_g_054b", "S07", "whatsapp_group", "casual_hangout", "Amit", ["Rahul", "Karan", "Neha"], iso(2026, 12, 3, 19, 12), "Shayad Rohit bhi join karega agar uski flight time pe land hui toh.")

    add_msg("wa_g_055", "S07", "whatsapp_group", "casual_hangout", "Rahul", ["Amit", "Karan", "Neha"], iso(2026, 12, 4, 8, 30), "Turf booked for Saturday 7 PM! Receipt group mein daal di.")
    add_event("wa_g_055", p_s07_1, "done")

    add_msg("wa_g_056", "S07", "whatsapp_group", "casual_hangout", "Amit", ["Rahul", "Karan", "Neha"], iso(2026, 12, 4, 8, 35), "Splitwise pe add kar dena bhai.")
    m = add_msg("wa_g_057", "S07", "whatsapp_group", "casual_hangout", "Rahul", ["Amit", "Karan", "Neha"], iso(2026, 12, 4, 8, 37), "Haan aaj shaam tak Splitwise pe expense daal dunga.")
    add_promise(m, "Rahul", "Amit", "add the turf booking expense on Splitwise", "aaj shaam tak", iso(2026, 12, 4, 18, 0), "aaj shaam tak Splitwise pe expense daal dunga", False, "pending")

    add_msg("wa_g_058", "S07", "whatsapp_group", "casual_hangout", "Neha", ["Amit", "Rahul", "Karan"], iso(2026, 12, 5, 18, 40), "Gatorade aur paani leke pahunch gayi hu gate pe.")
    add_event("wa_g_058", p_s07_4, "done")
    add_msg("wa_g_059", "S07", "whatsapp_group", "casual_hangout", "Karan", ["Neha", "Amit", "Rahul"], iso(2026, 12, 5, 18, 42), "Parking mein hu, 2 min mein aaya.")
    add_msg("wa_g_060", "S07", "whatsapp_group", "casual_hangout", "Amit", ["Rahul", "Karan", "Neha"], iso(2026, 12, 5, 20, 30), "Kya match tha bhai log, kal legs dard karenge 😂")

    # WhatsApp 1:1 (8)
    add_msg("wa_1_035", "S07", "whatsapp_1on1", "amit_karan", "Karan", ["Amit"], iso(2026, 12, 4, 21, 0), "Bhai woh mechanical keyboard switch tester bhej dena kal office aate waqt.")
    m = add_msg("wa_1_036", "S07", "whatsapp_1on1", "amit_karan", "Amit", ["Karan"], iso(2026, 12, 4, 21, 5), "Haan kal subah bag mein rakh lunga pakka.")
    p_s07_6 = add_promise(m, "Amit", "Karan", "bring the mechanical keyboard switch tester tomorrow morning", "kal subah", iso(2026, 12, 5, 9, 0), "kal subah bag mein rakh lunga pakka", False, "cancelled")

    add_msg("wa_1_037", "S07", "whatsapp_1on1", "amit_karan", "Karan", ["Amit"], iso(2026, 12, 5, 7, 45), "Bhai aaj WFH kar raha hu, switch tester rehne de abhi mat laana.")
    add_event("wa_1_037", p_s07_6, "cancelled")

    m = add_msg("wa_1_038", "S07", "whatsapp_1on1", "amit_karan", "Amit", ["Karan"], iso(2026, 12, 5, 7, 50), "Cool, Monday ko le aaunga.")
    add_promise(m, "Amit", "Karan", "bring the mechanical keyboard switch tester on Monday", "Monday ko", iso(2026, 12, 7, 18, 0), "Monday ko le aaunga", False, "pending")

    add_msg("wa_1_039", "S07", "whatsapp_1on1", "rahul_amit", "Rahul", ["Amit"], iso(2026, 12, 5, 21, 15), "Bhai Uber split ka 340 bhej dena.")
    m = add_msg("wa_1_040", "S07", "whatsapp_1on1", "rahul_amit", "Amit", ["Rahul"], iso(2026, 12, 5, 21, 20), "Abhi UPI kar raha hu 5 min mein.")
    p_s07_8 = add_promise(m, "Amit", "Rahul", "send 340 INR via UPI for Uber split", "5 min mein", iso(2026, 12, 5, 21, 25), "Abhi UPI kar raha hu 5 min mein", False, "done")

    add_msg("wa_1_041", "S07", "whatsapp_1on1", "rahul_amit", "Amit", ["Rahul"], iso(2026, 12, 5, 21, 23), "Sent on GPay, check kar.")
    add_event("wa_1_041", p_s07_8, "done")
    add_msg("wa_1_042", "S07", "whatsapp_1on1", "rahul_amit", "Rahul", ["Amit"], iso(2026, 12, 5, 21, 24), "Mil gaya, thanks!")

    # =========================================================================
    # SCENARIO S08 (TEST): Deadline Changes, Near-Duplicates & Cancellations (19 messages)
    # =========================================================================
    # WhatsApp Group (11)
    add_msg("wa_g_061", "S08", "whatsapp_group", "ops_handoff", "Priya", ["Rahul", "Amit", "Neha"], iso(2026, 12, 4, 16, 0), "Two pending items for Monday: staging cleanup script aur client billing CSV.")
    m = add_msg("wa_g_062", "S08", "whatsapp_group", "ops_handoff", "Rahul", ["Priya"], iso(2026, 12, 4, 16, 3), "Staging cleanup script kal shaam tak run karta hoon.")
    p_s08_1 = add_promise(m, "Rahul", "Priya", "run the staging cleanup script", "kal shaam tak", iso(2026, 12, 5, 18, 0), "Staging cleanup script kal shaam tak run karta hoon", False, "rescheduled")

    m = add_msg("wa_g_063", "S08", "whatsapp_group", "ops_handoff", "Rahul", ["Priya"], iso(2026, 12, 4, 16, 5), "Aur client billing CSV bhi kal shaam tak generate karke mail pe bhejta hoon.")
    p_s08_2 = add_promise(m, "Rahul", "Priya", "generate and send the client billing CSV", "kal shaam tak", iso(2026, 12, 5, 18, 0), "client billing CSV bhi kal shaam tak generate karke mail pe bhejta hoon", False, "done")

    add_msg("wa_g_064", "S08", "whatsapp_group", "ops_handoff", "Neha", ["Rahul"], iso(2026, 12, 4, 16, 10), "Staging cleanup se pehle snapshots backup le lena.")
    # Hard case: Sarcasm #3
    add_msg("wa_g_064b", "S08", "whatsapp_group", "ops_handoff", "Karan", ["Rahul", "Neha"], iso(2026, 12, 4, 16, 12), "Zaroor, bina backup liye hi prod DB drop kar dete hain, maza aayega 🙄")

    m = add_msg("wa_g_065", "S08", "whatsapp_group", "ops_handoff", "Rahul", ["Priya", "Neha"], iso(2026, 12, 5, 17, 15), "Priya, staging cleanup kal nahi, next Monday subah tak karunga kyunki Neha ke logs abhi archive ho rahe.")
    add_event(m, p_s08_1, "rescheduled", iso(2026, 12, 7, 9, 0))

    add_msg("wa_g_066", "S08", "whatsapp_group", "ops_handoff", "Priya", ["Rahul"], iso(2026, 12, 5, 17, 20), "Makes sense, billing CSV bhej de bas aaj.")
    add_msg("wa_g_067", "S08", "whatsapp_group", "ops_handoff", "Priya", ["Rahul"], iso(2026, 12, 5, 17, 46), "Checked the DM attachment, looks good.")
    add_msg("wa_g_068", "S08", "whatsapp_group", "ops_handoff", "Amit", ["Priya", "Rahul"], iso(2026, 12, 5, 17, 50), "Can someone also archive the old Jira sprint board?")
    m = add_msg("wa_g_069", "S08", "whatsapp_group", "ops_handoff", "Priya", ["Amit", "Rahul"], iso(2026, 12, 5, 17, 55), "सोमवार को मैं पुराना Jira sprint board close कर दूंगी.")
    add_promise(m, "Priya", "Amit", "close the old Jira sprint board on Monday", "सोमवार को", iso(2026, 12, 7, 18, 0), "सोमवार को मैं पुराना Jira sprint board close कर दूंगी", False, "pending")
    add_msg("wa_g_070", "S08", "whatsapp_group", "ops_handoff", "Amit", ["Priya"], iso(2026, 12, 5, 17, 56), "Thanks Priya!")

    # WhatsApp 1:1 (8)
    add_msg("wa_1_043", "S08", "whatsapp_1on1", "priya_rahul", "Rahul", ["Priya"], iso(2026, 12, 5, 17, 44), "Billing CSV mail kar diya hai with Nov-Dec reconciled rows.", ["client_billing_dec.csv"])
    add_event("wa_1_043", p_s08_2, "done")

    add_msg("wa_1_044", "S08", "whatsapp_1on1", "priya_rahul", "Priya", ["Rahul"], iso(2026, 12, 5, 17, 48), "Downloaded and verified, numbers match Stripe payout.")
    add_msg("wa_1_045", "S08", "whatsapp_1on1", "priya_rahul", "Rahul", ["Priya"], iso(2026, 12, 5, 18, 5), "Kal shaam ko deploy dry-run karenge kya?")
    add_msg("wa_1_046", "S08", "whatsapp_1on1", "priya_rahul", "Priya", ["Rahul"], iso(2026, 12, 5, 18, 8), "Nahi, Sunday evening chill rakhte hain, Monday 8 AM sharp milte hain.")
    # Hard case: Uncertainty / speculation ("shayad"), NOT a promise
    add_msg("wa_1_047", "S08", "whatsapp_1on1", "neha_karan", "Karan", ["Neha"], iso(2026, 12, 6, 11, 0), "Neha dark mode icons check kiye staging pe? Shayad aaj raat ek minor padding tweak karu.")
    add_msg("wa_1_048", "S08", "whatsapp_1on1", "neha_karan", "Neha", ["Karan"], iso(2026, 12, 6, 11, 5), "Haan sab sharp dikh rahe hain, zero broken assets.")
    add_msg("wa_1_049", "S08", "whatsapp_1on1", "neha_karan", "Neha", ["Karan"], iso(2026, 12, 6, 11, 7), "Badhiya, ab Monday launch ka wait hai bas.")
    add_msg("wa_1_050", "S08", "whatsapp_1on1", "neha_karan", "Neha", ["Karan"], iso(2026, 12, 6, 11, 9), "Yep, fingers crossed!")

    split = {
        "dev": {"scenario_ids": ["S01", "S02", "S09"]},
        "test": {"scenario_ids": ["S03", "S04", "S05", "S06", "S07", "S08"]},
    }

    (DATA_DIR / "messages.json").write_text(json.dumps(messages, indent=2, ensure_ascii=False), encoding="utf-8")
    (DATA_DIR / "gold_promises.json").write_text(json.dumps(promises, indent=2, ensure_ascii=False), encoding="utf-8")
    (DATA_DIR / "gold_events.json").write_text(json.dumps(events, indent=2, ensure_ascii=False), encoding="utf-8")
    (DATA_DIR / "split.json").write_text(json.dumps(split, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"Generated {len(messages)} messages, {len(promises)} promises, {len(events)} events in {DATA_DIR}")


if __name__ == "__main__":
    build_dataset()