"""
Entry point for the Medical Risk Prediction and Assessment System.

Run from the project root:

    python run.py

The web server then listens on http://127.0.0.1:5000
"""

from app import create_app

app = create_app()

if __name__ == "__main__":
    # debug=True is fine for a university demonstration project.
    # In production you would use a WSGI server (e.g. waitress/gunicorn)
    # and debug=False.
    app.run(host="127.0.0.1", port=5000, debug=True)
