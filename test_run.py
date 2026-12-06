from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import pandas as pd

from run import FILES, daily_queue, features


class QueueTest(unittest.TestCase):
    def test_capacity_per_day_and_stable_tie(self):
        data = pd.DataFrame({
            "approval_day": pd.to_datetime(["2018-06-01"] * 2 + ["2018-06-02"]),
            "order_id": ["b", "a", "c"], "late": [0, 1, 1],
        })
        selection = daily_queue(data, [0.8, 0.8, 0.1], slots=1)
        self.assertEqual(selection.order_id.tolist(), ["a", "c"])

    def test_promised_day_and_seller_history(self):
        orders = pd.DataFrame({
            "order_id": ["a", "b", "c"],
            "customer_id": ["one"] * 3,
            "order_purchase_timestamp": ["2018-01-01 08:00:00", "2018-01-02 08:00:00",
                                         "2018-01-03 08:00:00"],
            "order_approved_at": ["2018-01-01 10:00:00", "2018-01-02 10:00:00",
                                  "2018-01-03 10:00:00"],
            "order_estimated_delivery_date": ["2018-01-02", "2018-01-05", "2018-01-07"],
            "order_delivered_customer_date": ["2018-01-02 22:00:00", None, "2018-01-08 08:00:00"],
        })
        items = pd.DataFrame({"order_id": ["a", "a", "b", "c"], "seller_id": ["s"] * 4,
                              "order_item_id": [1, 2, 1, 1], "price": [10] * 4,
                              "freight_value": [2] * 4})
        refs = {"orders": orders, "order_items": items,
                "customers": pd.DataFrame({"customer_id": ["one"], "customer_state": ["SP"]}),
                "sellers": pd.DataFrame({"seller_id": ["s"], "seller_state": ["SP"]})}
        with TemporaryDirectory() as tmp:
            for key, ref in refs.items():
                ref.to_csv(Path(tmp) / FILES[key], index=False)
            table = features(Path(tmp)).set_index("order_id")
        self.assertEqual(table.late.to_dict(), {"a": 0, "b": 1, "c": 1})
        self.assertEqual(table.item_count.to_dict(), {"a": 2, "b": 1, "c": 1})
        self.assertEqual(table.seller_history_count.to_dict(), {"a": 0, "b": 0, "c": 1})


if __name__ == "__main__":
    unittest.main()
