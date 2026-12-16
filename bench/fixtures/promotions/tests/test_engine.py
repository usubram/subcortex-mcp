import unittest
from datetime import date
from decimal import Decimal

from promos import engine
from promos.cart import Cart, Line

WED = date(2026, 6, 10)


class EngineTests(unittest.TestCase):
    def test_discovers_every_rule(self):
        rules = engine.load_rules()
        self.assertEqual(len(rules), 60)
        self.assertEqual(len({r.code for r in rules}), 60)

    def test_every_rule_documents_its_business_rule(self):
        import importlib
        import pkgutil

        import promos.rules

        for info in pkgutil.iter_modules(promos.rules.__path__):
            doc = importlib.import_module(f"promos.rules.{info.name}").__doc__ or ""
            self.assertIn("Rule (signed off by finance", doc, info.name)

    def test_empty_cart_gets_nothing(self):
        self.assertEqual(engine.total_discount(Cart(lines=(), placed_on=WED)), Decimal(0))

    def test_total_never_exceeds_subtotal(self):
        cart = Cart(lines=(Line("X-1", "office", Decimal("0.50"), 1),), placed_on=WED, first_order=True)
        self.assertLessEqual(engine.total_discount(cart), cart.subtotal)

    def test_receipt_shape(self):
        cart = Cart(lines=(Line("X-1", "office", Decimal("10.00"), 2),), placed_on=WED)
        lines = engine.receipt_lines(cart)
        self.assertTrue(lines[0].startswith("subtotal 20.00"))
        self.assertTrue(lines[-1].startswith("total "))

    def test_rules_never_discount_outside_their_window(self):
        cart = Cart(lines=(Line("X-1", "office", Decimal("99.00"), 30),), placed_on=date(2025, 6, 1),
                    first_order=True)
        self.assertEqual(engine.total_discount(cart), Decimal(0))


if __name__ == "__main__":
    unittest.main()
