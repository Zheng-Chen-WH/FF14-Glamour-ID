"""单实例防多开守卫（基于 Qt QLocalServer）：重复启动时唤起已有主窗口。"""
from __future__ import annotations

from PySide6.QtCore import QObject, Signal
from PySide6.QtNetwork import QLocalServer, QLocalSocket


class SingleInstanceGuard(QObject):
    """通过本地命名管道/套接字确保同一时间只运行一个桌面端实例。"""

    activate_requested = Signal()

    def __init__(
        self,
        server_name: str = "FF14GlamourID_SingleInstance_v1",
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._server_name = server_name
        self._server: QLocalServer | None = None

    def try_acquire(self) -> bool:
        """尝试抢占单实例锁；已有实例在运行时发送唤起信号并返回 False。"""
        probe = QLocalSocket(self)
        probe.connectToServer(self._server_name)
        if probe.waitForConnected(200):
            probe.write(b"ACTIVATE\n")
            probe.flush()
            probe.waitForBytesWritten(200)
            probe.disconnectFromServer()
            probe.deleteLater()
            return False
        probe.abort()
        probe.deleteLater()

        QLocalServer.removeServer(self._server_name)
        server = QLocalServer(self)
        if not server.listen(self._server_name):
            server.deleteLater()
            return False
        server.newConnection.connect(self._on_new_connection)
        self._server = server
        return True

    def _on_new_connection(self) -> None:
        if self._server is None:
            return
        while self._server.hasPendingConnections():
            sock = self._server.nextPendingConnection()
            if sock is None:
                continue
            sock.waitForReadyRead(100)
            sock.readAll()
            sock.disconnectFromServer()
            sock.deleteLater()
            self.activate_requested.emit()

    def release(self) -> None:
        """释放单实例监听套接字。"""
        if self._server is not None:
            try:
                self._server.close()
            finally:
                self._server.deleteLater()
                self._server = None
        QLocalServer.removeServer(self._server_name)
