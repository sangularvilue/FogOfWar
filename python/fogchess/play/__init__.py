"""``fogchess.play`` — a local desktop GUI for playing Fog of War chess
against any engine of the bindings' registry or any trained network.

Run ``python -m fogchess.play`` (or ``fogchess-play``); see ``--help``.

* :mod:`~fogchess.play.server` — standard-library HTTP server on 127.0.0.1
  (JSON API + the single-page UI in ``static/index.html``).
* :mod:`~fogchess.play.session` — one game: referee, opponent thread, and
  the human's view (only the human's own observations reach the browser
  while the game runs; the fog lifts when it is over).
* :mod:`~fogchess.play.opponents` — engines (from ``fogchess.engine_info``)
  and network checkpoints (``fogchess.nn.NNAgent``, if PyTorch is installed).
* :mod:`~fogchess.play.app` — command line, native window (pywebview) or
  browser.
"""

from .app import main

__all__ = ["main"]
