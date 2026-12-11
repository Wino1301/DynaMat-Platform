"""
Process entry point: update the checkout, then hand over to the app.

Role
----
``python -m dynamat`` and the installed ``dynamat`` script both start here.
:func:`main` marks the session as running, lets
:mod:`dynamat.updater` bring the code up to date when the GUI is being
launched, and only then imports :mod:`dynamat.cli`, which owns argument
parsing and every command.

This module and :mod:`dynamat.updater` import nothing else of the platform
at module level.  That is what lets a bad update repair itself: when a
pulled commit breaks the app, the next launch still reaches the updater and
pulls the fix.  Keep it that way, and keep the name ``dynamat.cli.main``:
the launch that installs an update runs *this* file from the old version
against the new ``dynamat.cli``.

Related Modules
---------------
- :mod:`dynamat.updater` -- the launch-time code update
- :mod:`dynamat.cli` -- argument parsing, side commands, GUI dispatch
"""
from __future__ import annotations

import importlib
import sys
import traceback
from pathlib import Path


def _forget_loaded_package() -> None:
    """Drop every loaded ``dynamat`` module, so the next import reads the new files."""
    for name in list(sys.modules):
        if name == "dynamat" or name.startswith("dynamat."):
            del sys.modules[name]
    importlib.invalidate_caches()


def main() -> int:
    """
    Update the code if this is a GUI launch, then run the command line.

    An updater failure is printed and never blocks the launch.

    Returns
    -------
    int
        The exit code of :func:`dynamat.cli.main`.
    """
    # Held until this function returns: the open, locked file is what tells
    # another launch not to replace the code under this session.
    session = None
    try:
        from dynamat import updater

        session = updater.hold_session()
        if updater.is_gui_launch(sys.argv[1:]):
            result = updater.update_checkout()
            if result.updated:
                _forget_loaded_package()
                updater = importlib.import_module("dynamat.updater")
            updater.launch_notice = result.notice
    except Exception:
        print("DynaMat could not check for updates:", file=sys.stderr)
        traceback.print_exc()

    try:
        from dynamat.cli import main as cli_main

        return cli_main()
    finally:
        if session is not None:
            session.close()
            try:
                Path(session.name).unlink(missing_ok=True)
            except OSError:
                pass  # another launch is reading the mark and will clear it


if __name__ == "__main__":
    sys.exit(main())
