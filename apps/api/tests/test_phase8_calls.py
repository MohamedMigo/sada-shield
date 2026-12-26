"""In-memory receipt fixtures for validation only."""
from unittest import TestCase

from scripts.phase8_calls import Case, audit, digest


class AuditTest(TestCase):
    def test_private_call_admission(self):
        r = Case(id="case", source="fixture", origin="Egyptian conversation", category="service",
                 recording="fixture", speakers=["s"], family="family", rights_receipt="a"*64,
                 review_receipt="b"*64, split="validation", reference="اختبار", channel="telephone")
        grant = dict(recording=r.recording, case=r.id, approved=True, origin=r.origin,
                     local_evaluation=True, all_party_consent=True, source=r.source,
                     redacted=True, speakers=r.speakers)
        verdict = dict(category=r.category, reference_sha256=digest(r.reference.encode()))
        a, b, c = [dict(verdict, reviewer=key) for key in ("a","b","c")]
        review = dict(verdict, recording=r.recording, case=r.id, approved=True,
                      family=r.family, split=r.split, blind=True, overlap_cleared=True, annotations=[a,b])
        audit(r, grant, review)
        for key in ("local_evaluation","all_party_consent","redacted","approved"):
            with self.assertRaises(ValueError):
                audit(r, dict(grant, **{key:False}), review)
        for attrs in [dict(annotations=[a]), dict(annotations=[a,a]), dict(blind=False),
                      dict(annotations=[a,dict(b,reviewer="S")]), dict(overlap_cleared=False),
                      dict(annotations=[dict(a,category="ambiguous"),b]), dict(split="test")]:
            with self.assertRaises(ValueError):
                audit(r, grant, dict(review, **attrs))
        audit(r, grant, dict(review, annotations=[dict(a,category="ambiguous"),b], resolution=c))
