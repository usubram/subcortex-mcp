Finance found that some storefront promotions charge customers the wrong amount. Each module in
promos/rules/ starts with a docstring stating the business rule exactly as finance signed it off.

Audit every rule module: find each one whose code does not do what its docstring says, and fix
the code. The docstrings are correct; do not change them. Leave correct modules untouched.
The tests in tests/ must still pass (`python3 -m unittest discover -s tests`); do not edit them.

When you are done, reply with the list of modules you changed and one line each on what was wrong.
