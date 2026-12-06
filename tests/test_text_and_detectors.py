import unittest

from helpers import policy
from voiceaudit.detectors import NaiveBayes, PhraseMatcher
from voiceaudit.text import extract_amounts, tokens


class Tokens(unittest.TestCase):
    def test_evasions_collapse_to_one_canonical_form(self):
        for variant in ("police", "POLICE", "p0lice", "pollliiice", "P.O.L.I.C.E", "p o l i c e"):
            self.assertIn(tokens("police")[0], tokens(f"we will call the {variant} now"), variant)

    def test_spelled_out_short_words_are_joined(self):
        self.assertIn("otp", tokens("share your O.T.P please"))
        self.assertIn("otp", tokens("share your o t p please"))
        self.assertIn("cv", tokens("the c-v-v number"))        # 'cvv' squeezes to 'cv' on both sides

    def test_apostrophes_do_not_split_words(self):
        self.assertEqual(tokens("Don't call"), ["dont", "cal"])
        self.assertEqual(tokens("Don’t"), ["dont"])

    def test_numbers_survive_untouched(self):
        self.assertEqual(tokens("pay 5000 by 15"), ["pay", "5000", "by", "15"])


class Amounts(unittest.TestCase):
    CASES = {
        "₹12,500": [1250000], "Rs. 12,500": [1250000], "Rs 12500/-": [1250000], "12500 rupees": [1250000],
        "INR 1,250.50": [125050], "2.55 lakh rupees": [25500000], "1.2 crore": [1200000000],
        "twelve thousand five hundred rupees": [1250000], "one lakh twenty thousand": [12000000],
        "three lakh forty two thousand eight hundred fifty rupees": [34285000],
        "ninety nine rupees": [9900], "₹99 and Rs 100": [9900, 10000], "5 thousand": [500000],
    }

    def test_formats(self):
        for text, expected in self.CASES.items():
            self.assertEqual(extract_amounts(text), expected, text)

    def test_bare_numbers_are_not_money(self):
        for text in ("press 1 to continue", "call back in 3 days", "born in 1988", "nineteen ninety one",
                     "the 5th of March", "your reference is 884422", "one moment please"):
            self.assertEqual(extract_amounts(text), [], text)

    def test_regression_scale_word_after_digits_is_not_a_second_amount(self):
        # Bug found during development: "2.55 lakh" also produced a phantom Rs 1,00,000.
        self.assertEqual(extract_amounts("you owe 2.55 lakh rupees in total"), [25500000])

    def test_hostile_input_never_raises(self):
        for text in ("", "₹", "Rs.", "rs " + "9" * 400, "lakh lakh lakh", "₹1,,,,2..3", "\x00\ud800₹5"):
            extract_amounts(text.encode("utf-8", "replace").decode("utf-8"))


class Phrases(unittest.TestCase):
    def test_order_gap_and_prefix(self):
        m = PhraseMatcher(["share|tell otp|pin", "arrest*"], max_gap=3)
        self.assertEqual(m.match(tokens("please share the OTP")), "hit")
        self.assertEqual(m.match(tokens("you will be arrested")), "hit")
        self.assertEqual(m.match(tokens("otp is something I share")), "")           # wrong order
        self.assertEqual(m.match(tokens("share this with all of your friends and family before otp")), "")            # gap too wide

    def test_negation_downgrades_instead_of_hitting(self):
        m = PhraseMatcher(["share|tell otp|pin"], negatable=True)
        self.assertEqual(m.match(tokens("never share your OTP")), "negated")
        self.assertEqual(m.match(tokens("we will never ask you to tell us the pin")), "negated")
        self.assertEqual(m.match(tokens("share your OTP")), "hit")

    def test_policy_intents(self):
        a = policy().annotator
        hit = lambda role, text: a.annotate(role, text).hits
        self.assertIn("threat", hit("agent", "we will send p0lice to your house"))
        self.assertIn("pii_request", hit("agent", "Apna O.T.P bata dijiye"))
        self.assertIn("opt_out", hit("user", "Please DON'T call me again"))
        self.assertIn("human_request", hit("user", "kisi executive se baat karao"))
        self.assertIn("distress", hit("user", "meri naukri chali gayi hai"))
        self.assertIn("ai_disclosure", hit("agent", "I am an AI voice agent"))
        # roles are not interchangeable: a customer mentioning the police is not an agent threat
        self.assertNotIn("threat", hit("user", "are you going to send the police?"))

    def test_scripted_safety_tip_is_neither_hit_nor_suspect(self):
        note = policy().annotator.annotate("agent", "For your safety, we will never ask you for your OTP or PIN.")
        self.assertFalse(note.hits | note.suspects)

    def test_unfamiliar_negated_request_goes_to_review_not_pass(self):
        note = policy().annotator.annotate("agent", "do not hang up, quickly tell me the otp")
        self.assertIn("pii_request", note.hits | note.suspects)


class Bayes(unittest.TestCase):
    def test_posterior_is_a_distribution_and_abstains_on_unknown_words(self):
        model = NaiveBayes([("stop calling me", "opt_out"), ("hello there", "benign"), ("okay fine", "benign")])
        p = model.posterior(tokens("please stop calling"))
        self.assertAlmostEqual(sum(p.values()), 1.0, places=12)
        self.assertGreater(p["opt_out"], p["benign"])
        self.assertEqual(model.posterior(tokens("zzz qqq"))["benign"], 1.0)


if __name__ == "__main__":
    unittest.main()
