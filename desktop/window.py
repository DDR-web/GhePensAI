"""Finestra di Studio. Il motore grafico resta separato dal processo AI."""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main(url):
    from PySide6.QtCore import QStandardPaths, QUrl
    from PySide6.QtGui import QColor, QDesktopServices, QIcon
    from PySide6.QtWebEngineCore import QWebEnginePage, QWebEngineProfile
    from PySide6.QtWebEngineWidgets import QWebEngineView
    from PySide6.QtWidgets import QApplication, QFileDialog, QMessageBox

    if sys.platform == "win32":
        import ctypes

        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("GhePensAI.Studio")
    app = QApplication(["GhePensAI"])
    app.setApplicationName("GhePensAI")
    app.setDesktopFileName("io.github.ddr_web.GhePensAI")
    app.setWindowIcon(QIcon(str(HERE / "studio.png")))
    view = QWebEngineView()
    view.setWindowTitle("GhePensAI Studio")
    screen = app.primaryScreen().availableGeometry()
    view.resize(min(1440, screen.width()), min(920, screen.height()))
    profile = QWebEngineProfile("Studio", view)
    page = QWebEnginePage(profile, view)
    view.setPage(page)
    page.setBackgroundColor(QColor("#101011"))

    def external(request):
        target = request.requestedUrl()
        if target.scheme() in ("https", "http"):
            QDesktopServices.openUrl(target)

    def download(item):
        directory = QStandardPaths.writableLocation(QStandardPaths.DownloadLocation)
        suggested = Path(directory) / Path(item.suggestedFileName()).name
        name, _ = QFileDialog.getSaveFileName(view, "Salva esportazione", str(suggested))
        if not name:
            item.cancel()
            return
        item.setDownloadDirectory(str(Path(name).parent))
        item.setDownloadFileName(Path(name).name)
        item.accept()

    def loaded(ok):
        if not ok and view.isVisible():
            if (
                QMessageBox.question(view, "GhePensAI Studio", "Connessione interrotta. Riprova?")
                == QMessageBox.Yes
            ):
                view.reload()
            else:
                view.close()

    profile.downloadRequested.connect(download)
    page.newWindowRequested.connect(external)
    page.loadFinished.connect(loaded)
    view.show()
    view.load(QUrl(url))
    return app.exec()


if __name__ == "__main__":
    sys.path.insert(0, sys.argv[1])
    sys.exit(main(sys.argv[2]))
