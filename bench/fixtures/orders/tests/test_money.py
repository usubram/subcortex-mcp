import unittest
from decimal import Decimal

from orders.money import MoneyError, allocate, format_money, round_money, to_decimal


class RoundMoneyTests(unittest.TestCase):
    def test_half_away_from_zero(self):
        self.assertEqual(round_money(Decimal("2.675")), Decimal("2.68"))
        self.assertEqual(round_money(Decimal("-2.675")), Decimal("-2.68"))
        self.assertEqual(round_money(Decimal("1.005")), Decimal("1.01"))

    def test_plain_values(self):
        self.assertEqual(round_money(3), Decimal("3.00"))
        self.assertEqual(round_money("19.994"), Decimal("19.99"))


class ParseAndFormatTests(unittest.TestCase):
    def test_to_decimal(self):
        self.assertEqual(to_decimal("$1,234.50"), Decimal("1234.50"))
        self.assertEqual(to_decimal(0.1), Decimal("0.1"))
        with self.assertRaises(MoneyError):
            to_decimal(True)

    def test_format(self):
        self.assertEqual(format_money(Decimal("1234.5")), "$1,234.50")
        self.assertEqual(format_money(Decimal("-3"), "EUR"), "-3.00 EUR")


class AllocateTests(unittest.TestCase):
    def test_parts_sum_to_total(self):
        parts = allocate(Decimal("10.00"), [1, 1, 1])
        self.assertEqual(sum(parts), Decimal("10.00"))
        self.assertEqual(parts, [Decimal("3.34"), Decimal("3.33"), Decimal("3.33")])


if __name__ == "__main__":
    unittest.main()
