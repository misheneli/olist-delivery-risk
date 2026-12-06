WITH items AS (
  SELECT order_id, count(*) AS item_count, count(DISTINCT seller_id) AS seller_count,
         sum(price) AS price, sum(freight_value) AS freight,
         first(sellers.seller_id ORDER BY order_item_id, sellers.seller_id) AS seller_id,
         first(seller_state ORDER BY order_item_id, sellers.seller_id) AS seller_state
  FROM order_items
  JOIN sellers USING (seller_id)
  GROUP BY order_id
),
orders_with_labels AS (
  SELECT o.order_id, o.order_approved_at::DATE AS approval_day,
         o.order_estimated_delivery_date::DATE AS promise_day,
         o.order_estimated_delivery_date::DATE + 1 AS label_day,
         (o.order_delivered_customer_date IS NULL OR
          o.order_delivered_customer_date::DATE > o.order_estimated_delivery_date::DATE)::INT AS late,
         o.order_purchase_timestamp AS purchased,
         o.order_approved_at AS approved,
         c.customer_state, i.*
  EXCLUDE (order_id)
  FROM orders o
  JOIN items i USING (order_id)
  JOIN customers c USING (customer_id)
  WHERE o.order_approved_at IS NOT NULL
    AND o.order_estimated_delivery_date::DATE > o.order_approved_at::DATE
    AND o.order_estimated_delivery_date::DATE < DATE '2018-09-01'
),
events AS (
  SELECT seller_id, label_day, count(*) AS seen, sum(late) AS misses
  FROM orders_with_labels
  GROUP BY seller_id, label_day
),
history AS (
  SELECT seller_id, label_day,
         sum(seen) OVER (PARTITION BY seller_id ORDER BY label_day) AS seen,
         sum(misses) OVER (PARTITION BY seller_id ORDER BY label_day) AS misses
  FROM events
)
SELECT o.order_id, approval_day, promise_day, o.label_day, late,
       o.seller_id, customer_state, seller_state,
       item_count, seller_count, price, freight,
       (customer_state = seller_state)::INT AS same_state,
       date_diff('day', approval_day, promise_day) AS promised_days,
       date_diff('minute', purchased::TIMESTAMP, approved::TIMESTAMP) / 60.0 AS approval_hours,
       dayofweek(approval_day) AS weekday,
       coalesce(h.seen, 0)::INT AS seller_history_count,
       (coalesce(h.misses, 0) + 1.0) / (coalesce(h.seen, 0) + 10) AS seller_history_late_rate,
       h.label_day AS seller_history_as_of
FROM orders_with_labels o
ASOF LEFT JOIN history h
  ON o.seller_id = h.seller_id AND o.approval_day >= h.label_day
ORDER BY approval_day, o.order_id
