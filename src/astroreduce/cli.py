"""Command-line entry point for astroreduce."""

import argparse
import sys


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="astroreduce", description="Open the astroreduce GUI")
    parser.add_argument("file", nargs="?", default=None, help="FITS file to open on startup")
    return parser


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    args = build_parser().parse_args(argv)

    from PySide6.QtWidgets import QApplication

    from .macos import set_app_name
    from .main_window import MainWindow
    from .theme import apply_theme

    set_app_name("astroreduce")  # menu bar title on macOS instead of "Python"
    app = QApplication(sys.argv[:1])
    app.setApplicationName("astroreduce")
    app.setOrganizationName("astroreduce")
    apply_theme(app)

    window = MainWindow()
    if args.file:
        window._load_image(args.file)
    window.show()

    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
