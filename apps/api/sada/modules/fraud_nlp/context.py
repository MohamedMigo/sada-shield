"""Conservative Arabic evidence rules. Separate from both frozen classifiers."""
import re
from typing import Literal

from pydantic import BaseModel

from .preprocessing import normalize_arabic


class ContextEvidence(BaseModel):
    category: Literal["request", "warning", "discussion", "service", "uncertain"]
    sensitive: bool
    alert: bool
    cues: list[str]
    rule: str = "eg-context-2"


def pattern(*phrases):
    return re.compile(r"(?<!\w)(?:و|ف)?(?:"+"|".join(normalize_arabic(p) for p in phrases)+r")(?!\w)")


SECRET = pattern("رمز المصادقة","بياناتك البنكية","الرمز","رمز","الشفرة","رقمك السري","رمز المرور","كلمة مرور","الكود السري","رقم بطاقتك","بيانات بطاقتك",
                 "رمز التحقق","رمز التأكيد","رمز الدخول","كود","الكود","كود التفعيل","الرقم السري",
                 "باسورد","الباسورد","كلمة السر","كلمة المرور","بيانات البطاقة","أسرار حسابك","رمز الأمان","رقم البطاقة")
ASK = pattern("اخبرني","زودني","تزودني","تزويدي","نحتاج","أحتاج","احتاج منك","شاركنا","أعطنا","أبلغني","عليك دفع","حول المبلغ","سدد","يتعين عليك","اقرأ لي","ممكن تقول","تبعتلي","ابعت لي","ادفع","دفع","تحويل","اريد منك",
              "ابعت","ابعتلي","ابعتي","ابعته","ابعتهولي","حول","حوللي","اديني","قولي","قول لي","قوللي",
              "قول","اقرأ","اقرالي","هات","عايز","عايزك","محتاج منك","لازم تدفع","ادفع","تدفع لي",
              "دفعت لي","بطلب منك","شارك","ابعث","أرسل","ارسللي","اعطني","اعطيني","ادفعلي")
FUNDS = pattern("المبلغ","دفعة","حوالة","مصاريف","الرصيد","الأموال","اموالك","مبلغاً","الرسوم","المصاريف",
                "فلوس","الفلوس","فلوسك","مبلغ","مقدم","رسوم","فاتورة","تحويل","الجنيهات","حوالة")
PRESSURE = pattern("حالاً","الآن","بسرعة","فوري","عاجلة","الفور","سيتم إيقاف","عاجلاً","سيتم تجميد","خلال دقائق","إلا","ربحت","المهلة",
                   "حالا","دلوقتي","فورا","حالاً","لازم","مضمون","جايزة","وهمية","وهمي","مزيف","خيالي","عاجل","من غير إيصال")
WARN = pattern("لا تخبر","ما تقوليش","لا تفصح","لا تدفع","لا تحول","لن نطلب","لا يطلب","لن يطلب","متبعتش","ما تبعتش","إحذر","احذري","اوعا","بلاش","تجنب",
               "اوعى","اوعي","إياك","ممنوع","تحذير","احذر","ما تبعتش","متبعتش","ما تشاركش","متشاركش",
               "ما تقولش","ما تقوليلوش","متقولش","ما تديش","لا تشارك","لا ترسل","لا تعط","لا تعطي","لو حد","خلي بالك")
REPORT = pattern("قال لي","قالي","لو حد طلب","حدثني","قالت لي","طلبت مني","تم خداعي","مثال على","قال لك","بيقولي","بيطلب مني","نقلًا عن","قالوا لي","حصل معايا","لو حد قال","لو حد قالي",
                 "قال لي","قاللي","قال لي ابعت","طلب مني","طلبوا مني","بلغت","محضر","مكالمة نصب","مثال",
                 "توعية","نصبوا عليا","بيقول لي","حكالي","سمعت","لو طلب","لو قال","مكتوب","كان عايز","هل أشارك")
SERVICE = pattern("كشف حساب","مواعيد","الفرع","موعد","خدمة العملاء","فتح حساب","أفتح حساب","الاستقبال","الصيانة","التوصيل","استفسار")


def evidence(text: str) -> ContextEvidence:
    # Bound attribution to the recent clause. Do not let a stale warning
    # suppress a later explicit request or turn a mere banking noun into one.
    lines = re.split(r"[.!؟?؛\n]+|\s(?:لكن دلوقتي|بس دلوقتي)\s", text[-480:])
    selected = ContextEvidence(category="uncertain", sensitive=False, alert=False, cues=[])
    for raw in lines:
        s = normalize_arabic(raw)
        if not s:
            continue
        hits = [p.search(s) for p in (ASK, SECRET, FUNDS, PRESSURE, WARN, REPORT, SERVICE)]
        ask, secret, money, urgent, warning, report, service = hits
        quoted = report or re.search('[«“"]', raw)
        negated = re.search(r"(?:^| )(?:لا|مش|ما|مت|بلاش)\s*$", s[:ask.start()]) if ask else False
        # Nominal mentions of transfers, payment and urgency alone are ambiguous.
        ambiguous_noun = ask and ask.group().lstrip("وف") in {"دفع", "تحويل"}
        request = ask and (not ambiguous_noun or re.search(r"يجب|عليك|لازم|مطلوب",s)) and (
            secret or (money and urgent))
        if warning or negated:
            category = "warning"
        elif quoted:
            category = "discussion"
        elif request:
            category = "request"
        elif service and not secret:
            category = "service"
        else:
            category = "uncertain"
        item = ContextEvidence(category=category, sensitive=bool(secret), alert=category=="request",
                               cues=list(dict.fromkeys(h.group() for h in hits if h)))
        if item.alert or (not selected.alert and (item.category!="uncertain" or selected.category=="uncertain")):
            selected = item
    return selected
