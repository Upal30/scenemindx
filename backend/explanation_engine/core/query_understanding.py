"""
Part 7 — Query Understanding Engine supporting all 12 required intent categories
plus ordinal event references and follow-up detection in English, Bengali, and Banglish.
"""

from __future__ import annotations

import re
from typing import Any, Dict, Optional

INTENTS = [
    "GENERAL_VIDEO_SUMMARY",
    "EVENT_EXPLANATION",
    "TEMPORAL_ORDER",
    "EVENT_RELATIONSHIP",
    "OBJECT_IDENTIFICATION",
    "OBJECT_HISTORY",
    "EVENT_CHAIN_EXPLANATION",
    "MOMENT_RETRIEVAL",
    "HYPOTHESIS_INVESTIGATION",
    "VIDEO_MANIPULATION_ANALYSIS",
    "CONFIDENCE_EXPLANATION",
    "FOLLOW_UP_QUESTION",
]

_ORDINAL_MAP = {
    "first": 0, "1st": 0, "প্রথম": 0, "prothom": 0,
    "second": 1, "2nd": 1, "দ্বিতীয়": 1, "ditiyo": 1, "porer": 1,
    "third": 2, "3rd": 2, "তৃতীয়": 2, "tritiyo": 2,
    "fourth": 3, "4th": 3, "চতুর্থ": 3,
    "last": -1, "শেষ": -1, "shesh": -1,
}


def understand_query(
    query: str,
    has_prior_turn: bool = False,
) -> Dict[str, Any]:
    q = (query or "").strip()
    ql = q.lower()

    # Check ordinal event index reference (e.g., "Explain the second event")
    referenced_event_index: Optional[int] = None
    for word, idx in _ORDINAL_MAP.items():
        if re.search(rf"\b{re.escape(word)}\b", ql) or (ord(word[0]) > 127 and word in q):
            referenced_event_index = idx
            break

    # Intent classification (priority order: specific forensic/hypothesis -> specific task -> follow-up -> summary)
    if any(k in ql or k in q for k in ["manipulat", "deepfake", "fake", "mars", "ai generated", "ম্যানিপুলে", "নকল", "এডিট"]):
        intent = "VIDEO_MANIPULATION_ANALYSIS"
    elif any(k in ql or k in q for k in ["hypothesis", "hdeap", "verify", "contradict", "support", "প্রমাণ", "হাইপোথিসিস", "যাচাই"]):
        intent = "HYPOTHESIS_INVESTIGATION"
    elif any(k in ql or k in q for k in ["confidence", "calibrat", "uncertain", "reliable", "নিশ্চিত", "কনফিডেন্স", "অনিশ্চয়তা"]):
        intent = "CONFIDENCE_EXPLANATION"
    elif any(k in ql or k in q for k in ["chain", "next event", "why did", "cause", "reason", "কেন", "কারণ", "চেইন"]):
        intent = "EVENT_CHAIN_EXPLANATION"
    elif any(k in ql or k in q for k in ["relationship", "relate", "connect", "graph", "সম্পর্ক", "somporko", "গ্রাফ"]):
        intent = "EVENT_RELATIONSHIP"
    elif any(k in ql or k in q for k in ["before", "after", "order", "sequence", "chronolog", "আগে", "পরে", "ক্রম", "aage", "pore", "tarpor"]):
        intent = "TEMPORAL_ORDER"
    elif any(k in ql or k in q for k in ["find moment", "replay", "when does", "timestamp", "কখন", "kokhon", "রিপ্লে"]):
        intent = "MOMENT_RETRIEVAL"
    elif any(k in ql or k in q for k in ["track", "history", "where did", "persistence", "ট্র্যাক", "ইতিহাস"]):
        intent = "OBJECT_HISTORY"
    elif any(k in ql or k in q for k in ["which object", "what object", "kon object", "object", "who", "involved", "person", "motorcycle", "truck", "bag", "অবজেক্ট", "ব্যক্তি", "কে", "কোন"]):
        intent = "OBJECT_IDENTIFICATION"
    elif referenced_event_index is not None or any(k in ql or k in q for k in ["explain event", "this event", "event_", "ইভেন্টটি", "ঘটনাটি"]):
        intent = "EVENT_EXPLANATION"
    elif has_prior_turn and (len(ql.split()) <= 8 or any(k in ql or k in q for k in ["it", "that", "more", "elaborate", "detail", "আরো", "বিস্তারিত", "ওটা", "তারপর"])):
        intent = "FOLLOW_UP_QUESTION"
    else:
        intent = "GENERAL_VIDEO_SUMMARY"

    asks_intention_or_why = bool(
        re.search(r"\b(why|reason|intend|intention|motive|cause)\b", ql)
        or any(w in q for w in ["কেন", "উদ্দেশ্য", "কারণ"])
    )

    return {
        "intent": intent,
        "referenced_event_index": referenced_event_index,
        "asks_intention_or_why": asks_intention_or_why,
        "is_follow_up": intent == "FOLLOW_UP_QUESTION" or (has_prior_turn and referenced_event_index is not None),
    }
