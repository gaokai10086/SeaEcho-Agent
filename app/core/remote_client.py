import sys
import paramiko
from pathlib import Path
from app.core.config import SSH_HOST, SSH_PORT, SSH_USER, SSH_PASSWORD


class AutoDLClient:
    def __init__(self, host=SSH_HOST, port=SSH_PORT, user=SSH_USER, password=SSH_PASSWORD):
        self.host = host
        self.port = port
        self.user = user
        self.password = password
        self.ssh = None
        self.sftp = None

    def connect(self):
        """建立 SSH 与 SFTP 连接 🔌"""
        if self.ssh is None:
            self.ssh = paramiko.SSHClient()
            self.ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
            self.ssh.connect(
                hostname=self.host,
                port=self.port,
                username=self.user,
                password=self.password,
                timeout=30,
            )
            self.sftp = self.ssh.open_sftp()
            print(f"🔗 成功连接至云端服务器: {self.host}:{self.port}")

    def close(self):
        """关闭连接并释放资源 🔒"""
        if self.sftp:
            self.sftp.close()
            self.sftp = None
        if self.ssh:
            self.ssh.close()
            self.ssh = None

    def __enter__(self):
        self.connect()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()

    def upload_file(self, local_path: Path, remote_path: str):
        """上传本地文件到远程 📤"""
        self.connect()
        local_path = Path(local_path)
        remote_dir = str(Path(remote_path).parent)
        self.execute_command(f"mkdir -p {remote_dir}", stream_output=False)
        self.sftp.put(str(local_path), str(remote_path))
        print(f"  📤 上传成功: {local_path.name} ➔ {remote_path}")

    def download_file(self, remote_path: str, local_path: Path):
        """下载远程文件到本地 📥"""
        self.connect()
        local_path = Path(local_path)
        local_path.parent.mkdir(parents=True, exist_ok=True)
        self.sftp.get(str(remote_path), str(local_path))
        print(f"  📥 下载成功: {remote_path} ➔ {local_path.name}")

    def execute_command(self, command: str, stream_output: bool = True) -> tuple[str, str]:
        """
        执行远程 Shell 命令并支持实时流式回传进度 💻
        """
        self.connect()

        # 开启 get_pty=True 以便捕获 tqdm 等终端进度条输出
        stdin, stdout, stderr = self.ssh.exec_command(command, get_pty=stream_output)

        output_lines = []
        if stream_output:
            # 实时流式读取云端输出
            for line in iter(stdout.readline, ""):
                print(line, end="", flush=True)
                output_lines.append(line)
        else:
            output_lines = stdout.readlines()

        exit_status = stdout.channel.recv_exit_status()
        full_output = "".join(output_lines)
        err_output = stderr.read().decode("utf-8") if not stream_output else ""

        if exit_status != 0:
            raise RuntimeError(f"远程命令执行失败 (Exit Code {exit_status}):\n{full_output or err_output}")

        return full_output, err_output

    def execute_command_stream(self, command: str):
        """流式执行远程命令，逐行实时 yield 输出内容 ⚡"""
        self.connect()
        # 修正为正确的 self.ssh 对象
        transport = self.ssh.get_transport()
        channel = transport.open_session()
        channel.set_combine_stderr(True)  # 合并 stdout 和 stderr
        # 强制开启伪终端 (pty)，让云端 flush 立即生效
        channel.get_pty()
        channel.exec_command(command)

        # 逐行读取流数据
        stdout_file = channel.makefile("r", -1)
        for line in iter(stdout_file.readline, ""):
            yield line.strip()

        exit_status = channel.recv_exit_status()
        if exit_status != 0:
            raise RuntimeError(f"远程命令执行失败，退出状态码: {exit_status}")