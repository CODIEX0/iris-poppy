"""Allow ``python -m iris_desktop`` to start the desktop runtime."""

from iris_desktop.app import main


raise SystemExit(main())