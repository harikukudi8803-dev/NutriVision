"""CLI helper to create or promote a NutriVision admin user securely.

Usage:
    python create_admin.py --username admin --email admin@nutrivision.local
"""

import argparse
import getpass

from flask import Flask

from config import Config
from extensions import db
from models import User


def build_minimal_app():
    app = Flask(__name__)
    app.config.from_object(Config)
    db.init_app(app)
    return app


def main():
    parser = argparse.ArgumentParser(description="Create or promote a NutriVision admin account.")
    parser.add_argument("--username", required=True, help="Admin username")
    parser.add_argument("--email", required=True, help="Admin email address")
    parser.add_argument("--password", default=None, help="Admin password (if omitted, prompts securely)")
    args = parser.parse_args()

    password = args.password or getpass.getpass("Enter admin password (min 6 chars): ")
    if len(password) < 6:
        raise SystemExit("Password must be at least 6 characters.")

    app = build_minimal_app()
    with app.app_context():
        db.create_all()
        email = args.email.strip().lower()
        username = args.username.strip()

        user = User.query.filter((User.email == email) | (User.username == username)).first()
        if user:
            user.is_admin = True
            user.is_active = True
            user.set_password(password)
            action = "Promoted & updated existing"
        else:
            user = User(
                username=username,
                email=email,
                is_admin=True,
                is_active=True,
                daily_calorie_goal=2000,
            )
            user.set_password(password)
            db.session.add(user)
            action = "Created new"

        db.session.commit()
        print(f"{action} admin user: username={user.username}, email={user.email}")


if __name__ == "__main__":
    main()
