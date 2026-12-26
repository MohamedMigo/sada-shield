"""Bounded generative language channel. Only the independent evidence renderer reports scores."""
import json

# Each production composes safe Arabic clauses. No detected fact, number, URL,
# identity assertion or request for personal information can enter the stream.
# The model selects tokens, including register, advice and follow-up, in context.
INTRO = ("خلّينا", "ممكن", "الأفضل", "خلينا الأول", "تعالى", "الأحسن")
ACTIONS = {
    "voice": ("نراجع سياق الكلام", "نفصل بين الصوت وهوية المتصل", "نسمع الجزء اللي مش واضح تاني"),
    "language": ("نراجع نص المكالمة", "نتأكد من الكلمات اللي اتقالت", "نبص على سياق الطلب"),
    "summary": ("نراجع التفريغ", "نفهم سياق المكالمة", "نراجع أي طلب مستعجل"),
    "code": ("نحافظ على سرية البيانات", "نتجنب مشاركة أي كود", "نرفض مشاركة أي بيانات"),
    "safety": ("نتأكد من الجهة بطريقة مستقلة", "ناخد وقتنا قبل أي قرار", "نوقف أي تحويل لحد ما نتأكد"),
    "help": ("نبدأ بسؤال بسيط", "نراجع الموقف مع بعض", "نفكر في طريقة للتحقق"),
}
ENDING = (" بهدوء", " من غير استعجال", " قبل أي قرار", " سوا", "")
QUESTIONS = {
    "voice": ("الصوت كان واضح", "فيه دوشة في التسجيل", "فيه جزء محتاج تسمعه تاني"),
    "language": ("الكلام كان تحذير", "المتصل طلب منك حاجة", "فيه كلمة مش واضحة"),
    "summary": ("المكالمة كانت متوقعة", "فيه جزء مش واضح", "المتصل كان مستعجل"),
    "code": ("الطلب كان في مكالمة", "الطلب وصلك في رسالة", "فيه ضغط عشان ترد بسرعة"),
    "safety": ("عندك وسيلة رسمية للتحقق", "حد بيضغط عليك", "المكالمة انتهت"),
    "help": ("تحب نراجع الكلام", "عايز تعرف خطوات التحقق", "تحب نبدأ بالصوت"),
}


def slots(topic, observed):
    if not observed and topic in {"voice", "language", "summary"}:
        return (("ممكن", "تقدر"), (" تسألني عن", " تبدأ بسؤال عن"),
                (" التحقق من المتصل", " حماية بياناتك", " علامات الضغط"),
                (". ",), ("تحب نبدأ بإيه", "تحب نراجع خطوات التحقق"), ("؟",))
    return (INTRO, tuple(" " + v for v in ACTIONS[topic]), ENDING, (". ",),
            ("هل ", "طب ", ""), QUESTIONS[topic], ("؟",))


def grammar(parts):
    return "root ::= " + " ".join(
        "(" + " | ".join(json.dumps(x, ensure_ascii=False) for x in part) + ")" for part in parts)


def valid_prefix(parts, text, final=False):
    # Validate partial UTF-8 decoded output independently of llama.cpp.
    offsets = {0}
    for part in parts:
        next_offsets = set()
        for start in offsets:
            for value in part:
                if not final and value.startswith(text[start:]):
                    return True
                if text.startswith(value, start):
                    next_offsets.add(start + len(value))
        offsets = next_offsets
    return len(text) in offsets


def prompt(record):
    def clean(s):
        return "".join(c if ("ء" <= c <= "ي" or c in " ؟،.") else " " for c in s)[-220:]
    messages = [("system", "أنت مساعد أمان مصري. اكتب نصيحة قصيرة ثم سؤال متابعة مرتبط بآخر سؤال. "
                 "لا تصدر حكما على المتصل ولا تخترع نتائج. لا تطلب بيانات شخصية.")]
    for turn in record["history"]:
        messages.append(("user", clean(turn["question"])))
        if turn.get("followup"):
            messages.append(("assistant", clean(turn["followup"])))
    messages.append(("user", clean(record["question"])))
    return "".join(f"<|im_start|>{role}\n{value}<|im_end|>\n" for role, value in messages) + "<|im_start|>assistant\n"
