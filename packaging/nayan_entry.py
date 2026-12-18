"""Entry point for the frozen (double-clickable) build.

With no arguments it starts the dashboard and opens a browser, because that is
what someone who just double-clicked an icon expects. Everything else is passed
straight through to the normal CLI.
"""

import sys

if __name__ == "__main__":
    if len(sys.argv) == 1:
        sys.argv = [sys.argv[0], "watch"]
    from nayan.cli import main

    main()
