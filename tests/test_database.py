from database import session


def test_customer_seeded():
    with session() as conn:
        row = conn.execute(
            "SELECT * FROM customers WHERE customer_id = ?", ("CUS-20077",)
        ).fetchone()
    assert row is not None
    assert row["customer_name"] == "Arjun Mehta"


def test_account_linked_to_customer():
    with session() as conn:
        row = conn.execute(
            "SELECT * FROM accounts WHERE account_id = ?", ("ACC-20077",)
        ).fetchone()
    assert row is not None
    assert row["customer_id"] == "CUS-20077"


def test_policy_payment_terms():
    with session() as conn:
        row = conn.execute(
            "SELECT * FROM policies WHERE policy_id = ?", ("POL-IN-30091",)
        ).fetchone()
    assert row is not None
    assert row["auto_debit_allowed"] == 1


def test_audit_log_insert():
    with session() as conn:
        conn.execute(
            "INSERT INTO audit_log (request_id, actor, action, details, created_at) "
            "VALUES (?, ?, ?, ?, datetime('now'))",
            ("REQ-test", "test_actor", "test_action", "{}"),
        )
    with session() as conn:
        row = conn.execute(
            "SELECT * FROM audit_log WHERE request_id = ?", ("REQ-test",)
        ).fetchone()
    assert row is not None
    assert row["actor"] == "test_actor"
