"""
================================================================================
模块名称：SeaEcho-Agent 全栈服务统一生命周期管理脚本 (单进程纯净版) 🚀
模块路径：start_all.py
核心职责：
    1. 前置端口清理：防止孤儿进程死锁 8000 与 8501 端口 🧹
    2. 单进程拉起 FastAPI：杜绝 Uvicorn reload 引发的二次初始化与双重打印 ⚙️
    3. 弹性健康探针：40 秒容错轮询探测，确保后端模型和向量库就绪后再拉起前端 🔍
    4. 优雅进程回收：捕获 SIGINT (Ctrl+C) 与 SIGTERM，彻底释放所有资源 🛑
================================================================================
"""

import sys
import time
import signal
import subprocess
import json
import os
import shutil
import requests
from pathlib import Path
from urllib.parse import urlparse

from app.core.config import QDRANT_URL

PROJECT_ROOT = Path(__file__).resolve().parent
BACKEND_PORT = int(os.getenv("SEA_ECHO_BACKEND_PORT", "8000"))
FRONTEND_PORT = int(os.getenv("SEA_ECHO_FRONTEND_PORT", "8501"))
if not all(1 <= port <= 65535 for port in (BACKEND_PORT, FRONTEND_PORT)) or BACKEND_PORT == FRONTEND_PORT:
    raise ValueError("SeaEcho-Agent 的前后端端口必须有效且不同")
PYTHON_EXE = sys.executable  # 获取当前虚拟环境的 Python 解释器绝对路径
QDRANT_CONTAINER_NAME = os.getenv("QDRANT_CONTAINER_NAME", "seaecho-qdrant")
QDRANT_IMAGE = os.getenv("QDRANT_IMAGE", "docker.io/qdrant/qdrant:latest")


class ServiceManager:
    """全栈服务进程生命周期管理器 ⚙️"""

    def __init__(self):
        self.backend_proc = None
        self.frontend_proc = None

    def clean_existing_ports(self):
        """启动前自动强杀占用 8000 和 8501 端口的历史残留孤儿进程 🧹"""
        print(f"🧹 [0/3] 正在检查并清理历史残留端口 ({BACKEND_PORT}, {FRONTEND_PORT})...")
        for port in [BACKEND_PORT, FRONTEND_PORT]:
            # 兼容 Unix/macOS 系统，安全静默清理
            subprocess.run(
                f"lsof -ti:{port} | xargs kill -9 2>/dev/null || true",
                shell=True,
            )
        time.sleep(1)

    @staticmethod
    def _is_local_qdrant() -> bool:
        """只有本机 Qdrant 需要由编排脚本负责启动。"""
        if not QDRANT_URL:
            return True
        return urlparse(QDRANT_URL).hostname in {"localhost", "127.0.0.1", "::1"}

    @staticmethod
    def _podman_run(*args, check=True):
        podman = shutil.which("podman")
        if not podman:
            raise RuntimeError("未找到 podman 命令，请先安装 Podman Desktop")
        return subprocess.run(
            [podman, *args],
            cwd=str(PROJECT_ROOT),
            text=True,
            capture_output=True,
            check=check,
        )

    def ensure_qdrant(self, timeout: int = 45) -> bool:
        """启动 Podman machine 与 Qdrant 容器，并等待 6333 端口可用。"""
        if not self._is_local_qdrant():
            return True

        # A shared Qdrant can already be ready while Podman control is unavailable.
        try:
            ready = requests.get(QDRANT_URL.rstrip("/") + "/readyz", timeout=1.5)
            if ready.status_code == 200:
                print("✅ 已连接现有 Qdrant 服务。")
                return True
        except requests.RequestException:
            pass

        print("🗄️ [0/3] 正在检查并启动 Podman/Qdrant 服务...")
        try:
            # macOS 上 Podman 通过 machine 提供 Linux 虚拟机；Linux 上 info 已足够。
            info = self._podman_run("info", check=False)
            if info.returncode != 0:
                machines = self._podman_run("machine", "list", "--format", "json", check=False)
                machine_rows = json.loads(machines.stdout or "[]") if machines.returncode == 0 else []
                if not machine_rows:
                    self._podman_run("machine", "init")
                self._podman_run("machine", "start")

            inspect = self._podman_run(
                "inspect", "--format", "{{.State.Status}}", QDRANT_CONTAINER_NAME, check=False
            )
            if inspect.returncode != 0:
                # Podman 的 bind mount 要求宿主机目录先存在，否则会在
                # statfs 阶段直接失败。目录放在项目内，便于本地持久化。
                qdrant_storage = PROJECT_ROOT / ".qdrant_server"
                qdrant_storage.mkdir(parents=True, exist_ok=True)
                self._podman_run(
                    "run", "-d", "--name", QDRANT_CONTAINER_NAME,
                    "-p", "6333:6333",
                    "-v", f"{qdrant_storage}:/qdrant/storage",
                    QDRANT_IMAGE,
                )
            elif inspect.stdout.strip() != "running":
                self._podman_run("start", QDRANT_CONTAINER_NAME)
        except (OSError, subprocess.CalledProcessError, ValueError, RuntimeError) as exc:
            details = getattr(exc, "stderr", "") or str(exc)
            print(f"❌ Podman/Qdrant 启动失败: {details.strip()}")
            print("   请检查 Podman machine、Qdrant 镜像以及 6333 端口占用情况。")
            return False

        started = time.time()
        while time.time() - started < timeout:
            try:
                response = requests.get("http://localhost:6333/readyz", timeout=1.5)
                if response.status_code == 200:
                    print("✅ Qdrant 已就绪！")
                    return True
            except requests.exceptions.RequestException:
                pass
            time.sleep(1)
        print(f"❌ Qdrant 在 {timeout} 秒内未就绪，请检查容器 {QDRANT_CONTAINER_NAME} 日志。")
        return False

    def start_backend(self):
        """启动 FastAPI 后端进程 (显式单进程，不带 --reload，杜绝双份日志)"""
        print(f"⚙️ [1/3] 正在启动 FastAPI 后端服务 (端口: {BACKEND_PORT}, 单进程纯净启动)...")
        self.backend_proc = subprocess.Popen(
            [
                PYTHON_EXE,
                "-m",
                "uvicorn",
                "app.main:app",
                "--host",
                "0.0.0.0",
                "--port",
                str(BACKEND_PORT),
            ],
            cwd=str(PROJECT_ROOT),
        )

    def wait_for_backend_ready(self, timeout: int = 40) -> bool:
        """轮询探测后端健康状态接口"""
        print(f"🔍 [2/3] 正在探测后端健康状态 (超时阈值: {timeout}s)...")
        start_time = time.time()
        while time.time() - start_time < timeout:
            # 后端如果在导入阶段退出（例如外部依赖未启动），无需继续空等。
            if self.backend_proc is not None and self.backend_proc.poll() is not None:
                code = self.backend_proc.returncode
                print(f"❌ 后端进程已提前退出 (退出码: {code})，请查看上方后端日志。")
                return False
            try:
                res = requests.get(f"http://127.0.0.1:{BACKEND_PORT}/health", timeout=1.5)
                if res.status_code == 200:
                    cost = round(time.time() - start_time, 1)
                    print(f"✅ 后端服务已就绪！(探测耗时: {cost} 秒)")
                    return True
            except requests.exceptions.RequestException:
                pass
            time.sleep(1)
        print(f"❌ 后端服务在 {timeout} 秒内未完成启动，请检查上方日志。")
        return False

    def start_frontend(self):
        """启动 Streamlit 前端 Web 界面进程"""
        print(f"🎨 [3/3] 正在启动 Streamlit 前端 Web 界面 (端口: {FRONTEND_PORT})...")
        # 兼容 web_ui.py 位于根目录或 app/ 目录
        web_ui_path = PROJECT_ROOT / "web_ui.py"
        if not web_ui_path.exists():
            web_ui_path = PROJECT_ROOT / "app" / "web_ui.py"

        self.frontend_proc = subprocess.Popen(
            [
                PYTHON_EXE,
                "-m",
                "streamlit",
                "run",
                str(web_ui_path),
                "--server.port",
                str(FRONTEND_PORT),
                "--server.address",
                "127.0.0.1",
                "--server.headless",
                "true",
                # 首次启动时不要在终端询问使用统计邮箱，避免前端进程
                # 卡在 Email: 提示，导致 8501 端口尚未开始监听。
                "--browser.gatherUsageStats",
                "false",
            ],
            cwd=str(PROJECT_ROOT),
            stdin=subprocess.DEVNULL,
        )

    def wait_for_frontend_ready(self, timeout: int = 30) -> bool:
        """确认 Streamlit 已完成启动并开始监听 8501 端口。"""
        print(f"🔍 [3/3] 正在探测前端健康状态 (超时阈值: {timeout}s)...")
        started = time.time()
        while time.time() - started < timeout:
            if self.frontend_proc is not None and self.frontend_proc.poll() is not None:
                code = self.frontend_proc.returncode
                print(f"❌ Streamlit 进程已提前退出 (退出码: {code})，请检查上方前端日志。")
                return False
            try:
                response = requests.get(f"http://127.0.0.1:{FRONTEND_PORT}/_stcore/health", timeout=1.5)
                if response.status_code == 200:
                    print("✅ 前端服务已就绪！")
                    return True
            except requests.exceptions.RequestException:
                pass
            time.sleep(1)
        print("❌ Streamlit 前端在超时时间内未开始监听 8501 端口。")
        return False

    def stop_all(self):
        """优雅清理关停所有子进程"""
        print("\n🛑 正在接收终止信号，开始优雅关闭所有子服务...")

        if self.frontend_proc and self.frontend_proc.poll() is None:
            print("  └─ 正在停止 Streamlit 前端进程...")
            self.frontend_proc.terminate()
            try:
                self.frontend_proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self.frontend_proc.kill()

        if self.backend_proc and self.backend_proc.poll() is None:
            print("  └─ 正在停止 FastAPI 后端进程...")
            self.backend_proc.terminate()
            try:
                self.backend_proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self.backend_proc.kill()

        print("✨ 全部服务已彻底安全退出，端口已完全释放。")

    def run(self):
        """主控调度生命周期入口"""
        # 注册中断信号捕获 (Ctrl+C / kill)
        def signal_handler(sig, frame):
            self.stop_all()
            sys.exit(0)

        signal.signal(signal.SIGINT, signal_handler)
        signal.signal(signal.SIGTERM, signal_handler)

        try:
            self.clean_existing_ports()
            if not self.ensure_qdrant():
                self.stop_all()
                return
            self.start_backend()

            if self.wait_for_backend_ready():
                self.start_frontend()
                if not self.wait_for_frontend_ready():
                    self.stop_all()
                    return
                print("\n" + "=" * 62)
                print("🎉 SeaEcho-Agent 全栈智能体系统已完整就绪！")
                print(f"🌐 前端交互界面: http://localhost:{FRONTEND_PORT}")
                print(f"📖 后端接口文档: http://localhost:{BACKEND_PORT}/docs")
                print("💡 按下 Ctrl+C 可一键自动关闭全部前后端服务。")
                print("=" * 62 + "\n")

                # 阻塞主线程保持存活
                while True:
                    time.sleep(1)
            else:
                self.stop_all()

        except Exception as e:
            print(f"❌ 编排调度异常: {e}")
            self.stop_all()


if __name__ == "__main__":
    manager = ServiceManager()
    manager.run()
