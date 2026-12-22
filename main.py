"""ClipGuard application entry point, Qt6 dark review-desk theme, and exception hook."""

from __future__ import annotations

import argparse
import logging
import sys
import traceback
from pathlib import Path
from types import TracebackType

from app.config import CONFIG_DIR, AppConfig

DARK_STYLESHEET = """
QMainWindow, QDialog {
    background-color: #0b0f19;
    color: #e2e8f0;
    font-family: "Segoe UI", sans-serif;
    font-size: 12px;
}
QLabel {
    color: #cbd5e1;
}
QFrame#TopBar, QFrame#BottomPanel, QFrame#InspectorPanel, QFrame#ViewportCard {
    background-color: #111827;
    border: 1px solid #1e293b;
    border-radius: 7px;
}
QFrame#SummaryCard {
    background-color: #0f172a;
    border: 1px solid #1e293b;
    border-radius: 6px;
}
QLabel#BadgeLabel {
    background-color: #0f172a;
    color: #e2e8f0;
    border: 1px solid #263349;
    border-radius: 5px;
    padding: 4px 8px;
}
QPushButton, QToolButton {
    background-color: #1e293b;
    color: #e2e8f0;
    border: 1px solid #334155;
    border-radius: 5px;
    padding: 5px 11px;
    font-weight: 600;
}
QPushButton:hover, QToolButton:hover {
    background-color: #29374d;
    border-color: #475569;
}
QPushButton:pressed, QToolButton:pressed {
    background-color: #0f172a;
}
QPushButton:disabled {
    background-color: #131b2b;
    color: #475569;
    border-color: #1e293b;
}
QPushButton:checked, QPushButton#PillButton:checked {
    background-color: #1d4ed8;
    color: #ffffff;
    border-color: #3b82f6;
}
QPushButton#PrimaryButton {
    background-color: #2563eb;
    color: #ffffff;
    border: 1px solid #3b82f6;
}
QPushButton#PrimaryButton:hover {
    background-color: #1d4ed8;
}
QPushButton#DangerButton {
    background-color: #7f1d1d;
    color: #fecaca;
    border: 1px solid #ef4444;
}
QComboBox, QSpinBox, QLineEdit {
    background-color: #0f172a;
    color: #e2e8f0;
    border: 1px solid #334155;
    border-radius: 5px;
    padding: 4px 8px;
}
QComboBox::drop-down {
    border: none;
}
QComboBox QAbstractItemView {
    background-color: #0f172a;
    color: #e2e8f0;
    selection-background-color: #1d4ed8;
}
QListWidget, QTableWidget {
    background-color: #0d1320;
    color: #e2e8f0;
    border: 1px solid #1e293b;
    border-radius: 6px;
    outline: none;
}
QListWidget::item {
    padding: 7px 8px;
    border-bottom: 1px solid #162032;
    border-radius: 4px;
}
QListWidget::item:selected {
    background-color: #1e3a8a;
    color: #ffffff;
}
QListWidget::item:hover {
    background-color: #172338;
}
QHeaderView::section {
    background-color: #162032;
    color: #94a3b8;
    border: none;
    padding: 5px;
    font-weight: 600;
}
QGroupBox {
    border: 1px solid #1e293b;
    border-radius: 6px;
    margin-top: 10px;
    padding-top: 10px;
    font-weight: 700;
    color: #94a3b8;
}
QGroupBox::title {
    subcontrol-origin: margin;
    left: 10px;
    padding: 0 4px;
}
QProgressBar {
    background-color: #0f172a;
    border: 1px solid #334155;
    border-radius: 5px;
    text-align: center;
    color: #f8fafc;
    height: 18px;
}
QProgressBar::chunk {
    background-color: #2563eb;
    border-radius: 4px;
}
QCheckBox {
    color: #cbd5e1;
    spacing: 6px;
}
QSlider::groove:horizontal {
    height: 5px;
    background: #1e293b;
    border-radius: 2px;
}
QSlider::handle:horizontal {
    background: #38bdf8;
    width: 13px;
    margin: -4px 0;
    border-radius: 6px;
}
QMenu {
    background-color: #0f172a;
    color: #e2e8f0;
    border: 1px solid #334155;
}
QMenu::item:selected {
    background-color: #1d4ed8;
}
"""


def _setup_logging() -> Path:
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    log_file = CONFIG_DIR / "clipguard.log"
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        handlers=[
            logging.FileHandler(log_file, encoding="utf-8"),
            logging.StreamHandler(sys.stderr),
        ],
    )
    return log_file


def _install_exception_hook(log_file: Path) -> None:
    def _handle_exception(
        exc_type: type[BaseException],
        exc_value: BaseException,
        exc_tb: TracebackType | None,
    ) -> None:
        if issubclass(exc_type, KeyboardInterrupt):
            sys.__excepthook__(exc_type, exc_value, exc_tb)
            return
        tb_text = "".join(traceback.format_exception(exc_type, exc_value, exc_tb))
        logging.critical("Unhandled exception:\n%s", tb_text)
        try:
            from PySide6.QtWidgets import QApplication, QMessageBox

            if QApplication.instance() is not None:
                QMessageBox.critical(
                    None,
                    "ClipGuard — Unexpected Error",
                    f"An unexpected error occurred:\n\n{exc_value}\n\nDetails written to:\n{log_file}",
                )
        except Exception:
            pass

    sys.excepthook = _handle_exception


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="ClipGuard — FPS Anti-Cheat Review Desk")
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run built-in synthetic kinematic & anomaly detector verification and exit.",
    )
    parser.add_argument(
        "--mcp-port",
        type=int,
        default=None,
        help="Local 127.0.0.1 TCP port for the embedded Streamable HTTP MCP server (default: 8765).",
    )
    parser.add_argument(
        "--no-mcp",
        action="store_true",
        help="Disable starting the embedded MCP server on launch.",
    )
    args, qt_args = parser.parse_known_args(argv)

    log_file = _setup_logging()

    if args.self_test:
        from app.core.analyzer import run_self_test

        summary = run_self_test()
        print("ClipGuard Self-Test:", summary["status"])
        print(f"  Anomalous Risk Score : {summary['anomalous_risk_score']}/100  {summary['anomalous_counts']}")
        print(
            f"  Closet Legitbot Score: {summary['closet_risk_score']}/100  "
            f"({summary['closet_profile']['pattern_summary']})"
        )
        print(f"  Legit Risk Score     : {summary['legit_risk_score']}/100  {summary['legit_counts']}")
        return 0

    _install_exception_hook(log_file)

    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QApplication

    from app.ui.main_window import MainWindow

    QApplication.setHighDpiScaleFactorRoundingPolicy(
        Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
    )
    app = QApplication([sys.argv[0], *qt_args])
    app.setApplicationName("ClipGuard")
    app.setStyle("Fusion")
    app.setStyleSheet(DARK_STYLESHEET)

    config = AppConfig.load()
    if args.mcp_port is not None:
        config.mcp_port = max(1024, min(65535, int(args.mcp_port)))
    start_mcp = False if args.no_mcp else bool(config.mcp_enabled)

    win = MainWindow(config, start_mcp=start_mcp, mcp_port=config.mcp_port)
    win.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
