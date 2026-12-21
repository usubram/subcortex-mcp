Finance's nightly reconciliation failed: logs/nightly.log lists orders where our quoted net
amount differs from what the payment processor charged.

Find the cause and fix it in the code under orders/. The tests in tests/ describe the agreed
behaviour and must all pass when you are done (run them with `python3 -m unittest discover -s tests`).
Do not edit anything under tests/ or logs/. Keep the change minimal.

When you are done, reply with one short paragraph: the root cause(s) and the files you changed.
