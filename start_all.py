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
import requests
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
PYTHON_EXE = sys.executable  # 获取当前虚拟环境的 Python 解释器绝对路径


class ServiceManager:
    """全栈服务进程生命周期管理器 ⚙️"""

    def __init__(self):
        self.backend_proc = None
        self.frontend_proc = None

    def clean_existing_ports(self):
        """启动前自动强杀占用 8000 和 8501 端口的历史残留孤儿进程 🧹"""
        print("🧹 [0/3] 正在检查并清理历史残留端口 (8000, 8501)...")
        for port in [8000, 8501]:
            # 兼容 Unix/macOS 系统，安全静默清理
            subprocess.run(
                f"lsof -ti:{port} | xargs kill -9 2>/dev/null || true",
                shell=True,
            )
        time.sleep(1)

    def start_backend(self):
        """启动 FastAPI 后端进程 (显式单进程，不带 --reload，杜绝双份日志)"""
        print("⚙️ [1/3] 正在启动 FastAPI 后端服务 (端口: 8000, 单进程纯净启动)...")
        self.backend_proc = subprocess.Popen(
            [
                PYTHON_EXE,
                "-m",
                "uvicorn",
                "app.main:app",
                "--host",
                "0.0.0.0",
                "--port",
                "8000",
            ],
            cwd=str(PROJECT_ROOT),
        )

    def wait_for_backend_ready(self, timeout: int = 40) -> bool:
        """轮询探测后端健康状态接口"""
        print(f"🔍 [2/3] 正在探测后端健康状态 (超时阈值: {timeout}s)...")
        start_time = time.time()
        while time.time() - start_time < timeout:
            try:
                res = requests.get("http://localhost:8000/health", timeout=1.5)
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
        print("🎨 [3/3] 正在启动 Streamlit 前端 Web 界面 (端口: 8501)...")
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
                "8501",
                "--server.headless",
                "false",
            ],
            cwd=str(PROJECT_ROOT),
        )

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
            self.start_backend()

            if self.wait_for_backend_ready():
                self.start_frontend()
                print("\n" + "=" * 62)
                print("🎉 SeaEcho-Agent 全栈智能体系统已完整就绪！")
                print("🌐 前端交互界面: http://localhost:8501")
                print("📖 后端接口文档: http://localhost:8000/docs")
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