"""Bound local Qwen to paraphrases of the server's linguistic finding."""
from .dialogue import slots

FINDINGS = {
    "secret": ("فيه طلب لبيانات سرية", "الكلام فيه طلب لمعلومة خاصة"),
    "payment": ("فيه طلب دفع أو وصول", "واضح إن فيه طلب مالي أو طلب وصول"),
    "FRAUD_WARNING": ("الكلام فيه تنبيه أو نهي", "ممكن يكون ده تحذير"),
    "FRAUD_REPORT": ("شكله نقل لكلام سابق", "ممكن يكون وصف لموقف حصل"),
    "ORDINARY_CONVERSATION": ("السياق شكله يومي", "الكلام باين عادي"),
    "LEGITIMATE_INFORMATION": ("فيه كلام عن خدمة", "السياق شكله استفسار عن خدمة"),
    "UNCERTAIN": ("السياق مش كفاية", "المعنى لسه مش واضح"),
}


def grounded_slots(topic, observed, finding=None):
    if finding not in FINDINGS or not observed or topic not in {"language", "summary"}:
        return slots(topic, observed)
    return (FINDINGS[finding], ("، وده مش حكم على المتصل. ", "، وده مش إثبات للنية. "),
            ("نراجع نص المكالمة", "نتأكد من الكلام تاني"), ("؟",))
