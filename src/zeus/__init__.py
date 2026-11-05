"""zeus - a small, own-it-yourself harness for AI bug hunting.

The model backend is the Claude Code CLI (`claude -p`), which is already
authenticated with your Claude Pro/Max login - so there is no API key to set.
Importing the package still loads a .env if present, which is a convenient place
to pin optional settings like ZEUS_MODEL or ZEUS_TIMEOUT; it is not required.
"""

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    # python-dotenv is optional: zeus needs no secrets, so a missing .env loader
    # is fine. Environment variables set the usual way still apply.
    pass
