"""Explainable Arabic scope rules. These do not modify fitted preprocessing or scores."""
from dataclasses import dataclass
import re
from time import perf_counter
from typing import Literal

from pydantic import BaseModel

from . import context as lexicon
from .preprocessing import normalize_arabic

Category = Literal["DIRECT_SUSPICIOUS_REQUEST", "FRAUD_WARNING", "FRAUD_REPORT",
                   "LEGITIMATE_INFORMATION", "ORDINARY_CONVERSATION", "MIXED_CONTEXT", "UNCERTAIN"]
Risk = Literal["High Risk", "Suspicious", "Review Required", "No Clear Fraud Indicators"]


class Span(BaseModel):
    rule: str
    start: int
    end: int
    text: str


class Reading(BaseModel):
    category: Category
    spans: list[Span]
    active_secret: bool
    active_payment: bool
    pressure: bool
    incomplete: bool


class Lexical(BaseModel):
    tokens: int
    known: int
    generic_support: list[str]
    weak: bool
    baseline_s: float | None
    label: Literal["scam", "not_scam"] | None


class Advisory(BaseModel):
    policy: str
    reading: Reading
    lexical: Lexical | None
    agreement: Literal["agree", "disagree", "unavailable"]
    status: Risk
    reason: str
    reason_ar: str
    action: str
    action_ar: str


def words(pattern):
    # Match whole words, allowing a conjunction such as و attached to the first word.
    return re.compile(r"(?<!\w)[وف]?(?:" + pattern + r")(?!\w)")


def extend(old, pattern):
    return re.compile(words(pattern).pattern + "|" + old.pattern)


# Reuse the existing Egyptian and formal lexicons. Resolve their scope below.
RULES = {
    "credential": extend(lexicon.SECRET,
        r"(?:ال)?(?:كود|رمز) (?:التفعيل|التاكيد|الامان|التحقق|الرسالة|الدخول|التحويل)|"
        r"الرقم السري|الرقم الشخصي|الارقام السرية|كلمة سر(?:ك)?|الباسورد|باسوورد|otp|cvv|pin|"
        r"بيانات (?:الدخول|البطاقة|حسابك)|صورة (?:البطاقة|بطاقتك)|محتوي الرسالة"),
    "request": extend(lexicon.ASK,
        r"(?:ا|ت)?(?:بعت|بعتو|بعث|رسل|قول|ور|حول|شارك|سدد|ادفع)(?:ي|لي|لنا|ليها|هولي|وه|يه|نا|ها|ه|لنا)?|"
        r"تديني|تدفع|تقوللي|اكشف|سلم|وريني|تشاركني|تملي|ابعتلنا|ارسلوا|قدم لي|حوليلي|اديني|ابعثلي|حول لي|ممكن تدينا|نحتاج منك|ادفعوا|اتفضل ابعت|توريني|تكتبلي|ابعتيلي|اكتبلي|اكتب لي|ادخل|املي عليا|هاتلي|قوليلي|"
        r"تقرا لي|اقرا لي|زودنا|تزودنا|يجب عليك|مطلوب منك|محتاج(?:ين)?|ممكن اعرف|اكشف لي"),
    "money": extend(lexicon.FUNDS, r"عربون|رسوم|رسم|مصاريف|حوالة|دفعة|تامين|النقود|فلوس|رصيد|جنيه|اتعاب|تحويلة"),
    "urgency": extend(lexicon.PRESSURE, r"النهارده|دلوقتي|حالاً|حال(?:ا)?|سريعا|فور(?:ا)?|مستعجل|الحق|قبل ما|ضروري|باقي دقائق"),
    "pressure": words(r"هيتقفل|هنوقف|هيتوقف|حظر|هنجمد|سيغلق|تجميد|ايقاف|هتخسر|تلغي|تضيع|اخ(?:ر|يرة) فرصة|الجايزة|جائزة|ربحت|كسبت|مبروك|متقولش لحد|بيننا|سر بينا|محدش يعرف"),
    "claimed affiliation": words(r"(?:من|معاك|مع حضرتك|انا|موظف|مندوب|ممثل) (?:البنك|الدعم|الشرطة|خدمة العملاء|ادارة|قسم|شركة|البريد|الامن|بنك)|مباحث الانترنت"),
    "reassurance": words(r"متخافش|ما تخافش|ماتقلقش|متقلقش|ما تقلقش|اطمن|لا تقلق|مش نصب|مش احتيال|مضمون|امان|موثوق"),
    "conditional": words(r"لو|اذا|في حال(?:ة)?|ان طلب|مهما"),
    "attribution": extend(lexicon.REPORT,
        r"قالت|قالوا|قال|بيقول(?:وا|ي)?|بتقول|طلب(?:وا)? (?:منك|منها|منه)|طلبوا|طلبت مني|"
        r"وصلتني رسالة|بعتلي رسالة|تلقيت|اتصل بي|كلمني|حاولوا|تعرضت|وقعت ضحية|خدعني|نصب عليا|ذكرت|نقل عن|نص الرسالة|عبارة|الجملة"),
    "warning": extend(lexicon.WARN,
        r"اقفل(?:ي)?(?: الخط| المكالمة)?|انهي المكالمة|اغلق الخط|ارفض|بلغ عنه|خلي بالك|انتبه|توعية|"
        r"حذار|دي خدعة|ده نصب|ده احتيال|لا تستجب|لا تصدق|لا ينبغي|لا تفعل|ما تردش|ماتردش|محدش يطلب|لن نطلب"),
    "negation": words(r"مش (?:هنطلب|هطلب|هتطلب|عايز|طالب|محتاج)|(?:لا|لن|لم|مش|ما|اوعي|اوعا|بلاش|ممنوع|اياك|عدم) (?:ان )?(?:ت|ي|ن|ا)?(?:بعت|بعث|رسل|عطي?|دي|طلب|شارك|مشاركة|قول|قل(?!ق)|خبر|بلغ|دفع|حول|حولوا|تحويل|ارسال|كشف|فصح|حتاج|دخل|كتب|شارك|قرا)\w*|"
                      r"(?:ما ?|م)ت(?:بعت|شارك|قول|دي|دفع|حول|كتب|دخل|رسل|فصح)\w*ش|(?:اوعي|اوعا|بلاش|اياك|ممنوع)"),
    "service": extend(lexicon.SERVICE, r"كشف الحساب|الرقم الرسمي|ماكينة|الصراف|سعر الصرف|عمولة|رصيد الحساب|المواعيد|الدوام|استعلام|ساعات العمل|الفائدة|تجديد البطاقة|بطاقة جديدة|عنوان الفرع|حد السحب"),
    "everyday": words(r"(?:ال)?(?:مدرسة|جامعة|كلية|محاضرة|امتحان|مكتبة|مذاكرة|محطة|درس|واجب|مشروع|تمرين|ماتش|مباراة|نادي|غدا|غداء|عشاء|عشا|اكل|مطبخ|دكتور|طبيب|دواء|مستشفي|قطار|اتوبيس|تاكسي|مواصلات|اجتماع|شغل|سوق|خبز|عيش|سفر|رحلة|فيلم|قهوة|كتاب|حفلة|عيد ميلاد|مدرس|مطر)|"
                      r"نتقابل|هنتقابل|هنقابل|نتغدي|هنروح|عامل ايه|ازيك|صباح الخير|تصبح علي خير|نلتقي|هنذاكر|استناني"),
    "access": words(r"شارك الشاشة|شارك شاشتك|افتح الرابط|دوس علي اللينك|اضغط علي الرابط|نزل برنامج|ثبت التطبيق|فعل مشاركة الشاشة|اسمح لي بالتحكم|افتح الكاميرا"),
}
TOKEN = re.compile(r"[\w\u0610-\u061a\u064b-\u065f\u0670\u06d6-\u06ed]+")
BOUNDARY = re.compile(r"[.!؟?؛;\n]+|(?<!\w)(?:ولكن|لكن|انما|بس|بينما|بل)(?!\w)")
QUOTES = re.compile(r'«[^»\n]+»|“[^”\n]+”|"[^"\n]+"|‘[^’\n]+’')
GENERIC = set("في علي من الي عن بعد قبل مع او هو هي انا احنا انت ان ده دي هذا هذه لو ما مش لا هو كان فيه كده حد كان لك لي بس ايه دا اللي كل هنا الان num و يا انك تم عشان".split())


@dataclass(frozen=True)
class Cue:
    name: str
    first: int
    last: int
    span: Span


def scan(text, start, stop):
    # Index normalized words back to Python character offsets in the untouched input.
    tokens = []
    positions = {}
    offset = 0
    for match in TOKEN.finditer(text, start, stop):
        for token in normalize_arabic(match.group()).split():
            positions[offset] = len(tokens)
            tokens.append((token, match.start(), match.end()))
            offset += len(token) + 1
    normalized = " ".join(t[0] for t in tokens)
    cues = []
    for name, pattern in RULES.items():
        for match in pattern.finditer(normalized):
            i = positions[match.start()]
            j = i + match.group().count(" ")
            a, b = tokens[i][1], tokens[j][2]
            if name == "credential" and j+1 < len(tokens) and tokens[j+1][0] in {
                    "الخصم", "البرمجة", "البرنامج", "المشروع", "المادة", "المحاضرة", "المقرر", "البريد", "بريدي"}:
                continue
            if name == "warning" and match.group().removeprefix("و") == "لو حد":
                continue
            cues.append(Cue(name, i, j, Span(rule=name, start=a, end=b, text=text[a:b])))
    return sorted(cues, key=lambda c: c.first), [t[0] for t in tokens]


def analyze_context(text: str) -> Reading:
    spans = []
    for match in QUOTES.finditer(text):
        spans.append(Span(rule="quotation", start=match.start(), end=match.end(), text=match.group()))
    quotes = list(spans)
    warning = report = secret = transfer = pressure = unfinished = mentioned = False
    routine = service = bare_quote = False
    start = 0
    for stop, next_start in [(m.start(), m.end()) for m in BOUNDARY.finditer(text)] + [(len(text), len(text))]:
        cues, tokens = scan(text, start, stop)
        start = next_start
        if not tokens:
            continue
        spans.extend(c.span for c in cues)
        by = {}
        for cue in cues:
            by.setdefault(cue.name, []).append(cue)
        routine |= "everyday" in by
        service |= "service" in by
        targets = [c for c in cues if c.name in {"credential", "money"}]
        mentioned |= "credential" in by or "access" in by
        safety = "negation" in by or "warning" in by
        quoting = "attribution" in by
        if targets or "access" in by or any(t in {"احتيال", "نصب", "خدعة", "احتيالية"} for t in tokens):
            warning |= safety
            report |= quoting
        asks = [c for c in cues if c.name in {"request", "access"}]
        for ask in asks:
            # Nouns alone are not imperatives. Look for a local object and its governing verb.
            verb = tokens[ask.first].removeprefix("و")
            if verb in {"تحويل", "دفع", "دفعت", "حولت", "بعت"} and not any(
                    t in {"عليك", "مطلوب", "لازم", "يجب"} for t in tokens[max(0, ask.first-3):ask.first]):
                continue
            next_verb = next((c.first for c in asks if c.first > ask.last), len(tokens))
            nearby = [t for t in targets if ask.first <= t.first <= ask.last+7 and t.first < next_verb]
            if not nearby and verb.endswith(("ه", "هولي", "ها", "هالي")):
                nearby = [t for t in targets if 0 < ask.first - t.last <= 4][-1:]
            if ask.name == "request" and any(c.name == "access" and c.first == ask.first for c in cues):
                continue
            if not nearby and ask.name != "access":
                unfinished |= ask.last >= len(tokens)-2 and not routine and not service and not safety and not quoting
                continue
            negated = any(c.first <= ask.first <= c.last for c in by.get("negation", []))
            cited = any(s.start <= ask.span.start < s.end for s in quotes)
            reported = any(0 <= ask.first - c.first <= 10 and not re.search(
                r"[»”]|[،,]\s*(?:و?انا|دلوقتي|انت)", text[c.span.end:ask.span.start])
                for c in by.get("attribution", []))
            conditional = any(0 <= ask.first-c.first <= 12 for c in by.get("conditional", []))
            advised = any(c.first <= ask.first and ask.first-c.last <= 2 and
                          tokens[c.first] in {"اوعي", "اوعا", "بلاش", "اياك", "ممنوع"} for c in by.get("negation", []))
            if negated or advised:
                warning = True
                continue
            if conditional and reported and not safety and not cited and not any(
                    t in {"امبارح", "قبل", "امس"} for t in tokens):
                unfinished = True
                continue
            if cited or reported or (conditional and safety and any(
                    c.first > ask.last for c in by.get("warning", []))):
                bare_quote |= cited and not (quoting or safety)
                report |= reported
                continue
            if conditional and any(t in {"حد", "شخص", "احد", "طلب", "قال"} for t in tokens[max(0,ask.first-8):ask.first]):
                unfinished |= not safety
                continue
            if text[:ask.span.start].count('"') % 2 or text.rfind("«", 0, ask.span.start) > text.rfind("»", 0, ask.span.start):
                unfinished = True
                continue
            secret |= any(c.name == "credential" for c in nearby)
            transfer |= ask.name == "access" or any(c.name == "money" for c in nearby)
            pressure |= any(abs(c.first-ask.first) <= 10 for c in cues
                            if c.name in {"urgency", "pressure", "claimed affiliation"})
            left = min([ask.span.start] + [c.span.start for c in nearby])
            end = max([ask.span.end] + [c.span.end for c in nearby])
            spans.append(Span(rule="active request", start=left, end=end, text=text[left:end]))
    if secret or transfer:
        category = "MIXED_CONTEXT" if warning or report or bare_quote or any(s.rule == "reassurance" for s in spans) else "DIRECT_SUSPICIOUS_REQUEST"
    elif unfinished:
        category = "UNCERTAIN"
    elif warning:
        category = "FRAUD_WARNING"
    elif report:
        category = "FRAUD_REPORT"
    elif mentioned or bare_quote:
        category = "UNCERTAIN"
    elif service:
        category = "LEGITIMATE_INFORMATION"
    elif routine:
        category = "ORDINARY_CONVERSATION"
    else:
        category = "UNCERTAIN"
    return Reading(category=category, spans=sorted(spans, key=lambda s: (s.start, -s.end)),
                   active_secret=secret, active_payment=transfer, pressure=pressure, incomplete=unfinished)


def lexical(pipeline, text, prediction, elapsed):
    vec = pipeline["tfidf"]
    tokens = vec.build_tokenizer()(vec.build_preprocessor()(text))
    known = sum(t in vec.vocabulary_ for t in tokens)
    support = prediction.supporting_terms if prediction else []
    general = [t for t in support if set(t.split()) <= GENERIC]
    return Lexical(tokens=len(tokens), known=known, generic_support=general,
                   weak=known < 2 or known * 2 < len(tokens) or len(general) == len(support),
                   label=prediction.label if prediction else None, baseline_s=elapsed)


def decide(reading: Reading, baseline: Lexical | None = None, camel=None) -> Advisory:
    """Ordered, inspectable decisions. No scores are rescaled, combined or calibrated."""
    tf = baseline.label if baseline else None
    agreement = "unavailable" if not tf or not camel else "agree" if tf == camel else "disagree"
    high, watch, review, clear = "High Risk", "Suspicious", "Review Required", "No Clear Fraud Indicators"
    category = reading.category
    if reading.active_secret:
        status, en, ar = high, "An active request targets private information. Reassurance does not cancel it.", "فيه طلب مباشر لبيانات سرية، حتى لو الكلام فيه تطمين."
    elif reading.active_payment and reading.pressure:
        status, en, ar = watch, "A payment or access request is paired with pressure or a claimed role.", "طلب دفع أو وصول للجهاز مع استعجال أو ادعاء صفة."
    elif reading.active_payment or reading.incomplete:
        status, en, ar = review, "The request or its purpose is incomplete. Check the surrounding conversation.", "الطلب أو سببه مش واضح. راجع باقي الكلام."
    elif category in {"FRAUD_WARNING", "FRAUD_REPORT"}:
        status = review if tf == camel == "scam" else clear
        if category == "FRAUD_WARNING":
            en, ar = "Protective or negative wording frames the mention. No active request was resolved.", "الكلام فيه تحذير أو نهي، ومفيش طلب مباشر واضح."
        else:
            en, ar = "The request appears attributed to another speaker or a past incident.", "الكلام بيحكي عن موقف أو بينقل طلب حد تاني."
        if status == review:
            en += " Both classifiers flag the text."
            ar += " النموذجين رصدوا إشارة مقلقة."
    elif category in {"LEGITIMATE_INFORMATION", "ORDINARY_CONVERSATION"}:
        if camel == "scam" or (tf == "scam" and not baseline.weak):
            status, en, ar = review, "A model flags apparently routine language. The evidence conflicts.", "الكلام شكله عادي بس فيه إشارة من نموذج محتاجة مراجعة."
        else:
            status, en, ar = clear, "Routine language with no resolved risky request. Generic terms alone cannot establish intent.", "الكلام عادي ومفيش طلب خطر واضح. الكلمات العامة لوحدها مش دليل."
    elif tf == camel == "scam" and not baseline.weak and not any(
            s.rule in {"quotation", "conditional", "negation"} for s in reading.spans):
        status, en, ar = watch, "Both classifiers flag the language with lexical support. Intent remains unresolved.", "النموذجين رصدوا نمط مقلق، بس النية مش مؤكدة."
    else:
        status, en, ar = review, "Insufficient context or conflicting evidence. No reliable conclusion.", "السياق مش كافي أو الأدلة مختلفة. محتاجين نراجع."
    action, action_ar = {
        high: ("Do not disclose credentials. End contact and verify independently.", "ما تشاركش بياناتك. اقفل واتحقق من قناة رسمية."),
        watch: ("Pause the request. Verify through an independently known channel.", "وقف الطلب واتأكد بنفسك من جهة موثوقة."),
        review: ("Get more context before acting. Check any transcript errors.", "راجع النص والسياق قبل أي تصرف."),
        clear: ("Keep credentials private. This does not establish safety.", "خلي بياناتك سرية. ده مش ضمان للأمان."),
    }[status]
    return Advisory(policy="ar-scope-1", reading=reading, lexical=baseline, agreement=agreement,
                    status=status, reason=en, reason_ar=ar, action=action, action_ar=action_ar)


def assess(text, loader, comparison=None):
    from .model import ModelUnavailable, predict_text
    from sada.schemas import FraudPrediction
    details = None
    try:
        pipeline = loader()
        start = perf_counter()
        try:
            prediction = FraudPrediction(**predict_text(pipeline, text))
        except ValueError:
            prediction = None
        details = lexical(pipeline, text, prediction, perf_counter()-start)
    except ModelUnavailable:
        pass
    return decide(analyze_context(text), details, comparison.label if comparison else None)


def live_cue(advisory, boundary):
    """Notify once for a newly completed private-data request, never a preview."""
    r = advisory.reading
    fresh = [s for s in r.spans if s.end > boundary]
    alert = any(s.rule == "active request" and any(
        t.rule == "credential" and s.start <= t.start and t.end <= s.end for t in r.spans)
        for s in fresh)
    name = {"FRAUD_WARNING": "warning", "FRAUD_REPORT": "discussion",
            "LEGITIMATE_INFORMATION": "service"}.get(r.category, "uncertain")
    return lexicon.ContextEvidence(category="request" if alert else name, rule=advisory.policy,
        sensitive=any(s.rule == "credential" for s in fresh), alert=alert,
        cues=list(dict.fromkeys(s.text for s in fresh if s.rule != "active request"))[:8])
