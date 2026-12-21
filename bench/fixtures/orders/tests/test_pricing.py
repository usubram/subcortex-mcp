import unittest
from datetime import date
from decimal import Decimal

from orders.catalog import Catalog, Product
from orders.pricing import Coupon, Order, OrderLine, PricingError, quote

CATALOG = Catalog([
    Product("PEN", "Gel pen", Decimal("1.35")),
    Product("BOOK", "Notebook", Decimal("4.99"), tax_class="reduced", tags=frozenset({"paper"})),
    Product("LAMP", "Desk lamp", Decimal("39.00")),
])
DAY = date(2026, 3, 2)


def order(*lines, region="DE", coupon=None):
    return Order(tuple(OrderLine(s, q) for s, q in lines), region, DAY, coupon)


class BulkDiscountTests(unittest.TestCase):
    def test_exactly_threshold_gets_discount(self):
        q = quote(order(("PEN", 10)), CATALOG)
        # 10 x 1.35 = 13.50, minus 5% = 12.825 -> 12.83 net
        self.assertEqual(q.lines[0].net, Decimal("12.83"))

    def test_below_threshold_no_discount(self):
        q = quote(order(("PEN", 9)), CATALOG)
        self.assertEqual(q.lines[0].net, Decimal("12.15"))


class TaxAndTotalsTests(unittest.TestCase):
    def test_reduced_rate_and_total(self):
        q = quote(order(("BOOK", 2), ("LAMP", 1)), CATALOG)
        self.assertEqual([l.tax for l in q.lines], [Decimal("0.70"), Decimal("7.41")])
        self.assertEqual(q.total, Decimal("57.09"))

    def test_lines_add_up(self):
        q = quote(order(("PEN", 3), ("BOOK", 1), ("LAMP", 2), region="US-CA"), CATALOG)
        self.assertEqual(q.total, sum(l.net + l.tax for l in q.lines))


class CouponTests(unittest.TestCase):
    def test_tagged_coupon_only_hits_paper(self):
        q = quote(order(("BOOK", 2), ("LAMP", 1), coupon=Coupon("PAPER10", percent=Decimal("10"),
                                                              only_tags=frozenset({"paper"}))), CATALOG)
        self.assertEqual(q.lines[0].coupon_share, Decimal("1.00"))
        self.assertEqual(q.lines[1].coupon_share, Decimal("0"))

    def test_amount_coupon_never_negative(self):
        q = quote(order(("PEN", 1), coupon=Coupon("BIG", amount=Decimal("50"))), CATALOG)
        self.assertEqual(q.net, Decimal("0.00"))


class ValidationTests(unittest.TestCase):
    def test_unknown_region(self):
        with self.assertRaises(PricingError):
            quote(order(("PEN", 1), region="XX"), CATALOG)


if __name__ == "__main__":
    unittest.main()
