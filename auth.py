"""
auth.py  -  Internal login (Operations Analyst / Admin)
-------------------------------------------------------
Users are stored in SQLite with salted PBKDF2 password hashes.
Default accounts are created on first run (CHANGE THEM before real use):
    admin    / Admin@123    (can upload data)
    analyst  / Analyst@123  (view dashboards, drill-down, export)
New users who register through the app always get the Analyst role.
"""
import hashlib
import hmac
import os
import sqlite3

DB_PATH = os.path.join("data", "app.db")


def _conn():
    os.makedirs("data", exist_ok=True)
    return sqlite3.connect(DB_PATH)


def _hash(password: str, salt: bytes) -> str:
    return hashlib.pbkdf2_hmac("sha256", password.encode(), salt, 120_000).hex()


def create_user(username: str, password: str, role: str = "Analyst"):
    username = username.strip().lower()
    if len(username) < 3 or len(password) < 6:
        return False, "Username needs 3+ characters and password 6+ characters."
    salt = os.urandom(16)
    try:
        with _conn() as c:
            c.execute("INSERT INTO users VALUES (?,?,?,?)",
                      (username, salt.hex(), _hash(password, salt), role))
        return True, "Account created. You can log in now."
    except sqlite3.IntegrityError:
        return False, "That username already exists."


def init_users():
    with _conn() as c:
        c.execute("""CREATE TABLE IF NOT EXISTS users(
                       username TEXT PRIMARY KEY, salt TEXT, pw_hash TEXT, role TEXT)""")
        n = c.execute("SELECT COUNT(*) FROM users").fetchone()[0]
    if n == 0:
        create_user("admin", "Admin@123", "Admin")
        create_user("analyst", "Analyst@123", "Analyst")


def verify(username: str, password: str):
    """Returns the user's role if the login is correct, else None."""
    with _conn() as c:
        row = c.execute("SELECT salt, pw_hash, role FROM users WHERE username=?",
                        (username.strip().lower(),)).fetchone()
    if not row:
        return None
    salt, stored, role = row
    ok = hmac.compare_digest(_hash(password, bytes.fromhex(salt)), stored)
    return role if ok else None
