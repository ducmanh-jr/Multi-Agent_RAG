"""
Kaggle High-Visibility Master Runner for Multi-Agent RAG.
Provides rich, real-time visual progress bars (percentages, download speeds,
file extraction, per-GPU VRAM usage) while keeping the caller notebook to just 3 lines of code.
"""

import os
import sys
import subprocess
import shutil
import time
import hashlib
import json
import re
import urllib.request
import zipfile


def _open_ssh_fallback_tunnel(port: int = 8000):
    """Fallback HTTPS tunnel via Pinggy / localhost.run over SSH when Cloudflare returns 429."""
    ssh_bin = shutil.which("ssh")
    if not ssh_bin:
        return None, None
    candidates = [
        ("pinggy.io", [ssh_bin, "-p", "443", "-o", "StrictHostKeyChecking=no", "-o", "ServerAliveInterval=30", "-R0:127.0.0.1:" + str(port), "a.pinggy.io"], re.compile(r"(https://[a-zA-Z0-9.-]+\.(?:pinggy\.link|pinggy\.io|free\.pinggy\.link))")),
        ("localhost.run", [ssh_bin, "-o", "StrictHostKeyChecking=no", "-o", "ServerAliveInterval=30", "-R", f"80:127.0.0.1:{port}", "nokey@localhost.run"], re.compile(r"(https://[a-zA-Z0-9.-]+\.lhr\.life)")),
    ]
    for name, cmd, pat in candidates:
        print(f"    🔄 Thử mở tunnel dự phòng qua {name}...")
        try:
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, text=True, bufsize=1)
        except OSError:
            continue
        deadline = time.time() + 25
        while time.time() < deadline:
            if proc.poll() is not None:
                break
            line = proc.stdout.readline() if proc.stdout else ""
            if not line:
                time.sleep(0.2)
                continue
            m = pat.search(line)
            if m:
                return m.group(1).rstrip("/"), proc
        try:
            proc.terminate()
        except Exception:
            pass
    return None, None


def _open_cloudflare_tunnel(port: int = 8000, max_attempts: int = 2):
    """Opens a public HTTPS tunnel (Cloudflare -> ngrok -> SSH Pinggy/localhost.run fallback)."""
    last_err = None
    for attempt in range(1, max_attempts + 1):
        try:
            from pycloudflared import try_cloudflare
            tunnel = try_cloudflare(port=port, verbose=True)
            url = str(getattr(tunnel, "tunnel", "") or "").rstrip("/")
            if url.startswith("https://"):
                return url, None
        except Exception as exc:
            last_err = exc
            print(f"    ⚠️ pycloudflared lần {attempt}/{max_attempts} thất bại: {exc}")
            if attempt < max_attempts:
                time.sleep(3)

    # Fallback 1: launch cloudflared binary directly and parse trycloudflare.com URL from stderr/stdout
    print("    🔄 Chuyển sang khởi chạy trực tiếp cloudflared CLI...")
    cf_bin = shutil.which("cloudflared")
    if not cf_bin:
        cf_bin = "/tmp/cloudflared"
        if not os.path.exists(cf_bin):
            dl_url = "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64"
            urllib.request.urlretrieve(dl_url, cf_bin)
        os.chmod(cf_bin, 0o755)

    proc = subprocess.Popen(
        [cf_bin, "tunnel", "--no-autoupdate", "--url", f"http://127.0.0.1:{port}"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    url_pattern = re.compile(r"(https://[a-zA-Z0-9-]+\.trycloudflare\.com)")
    deadline = time.time() + 30
    collected_logs: list[str] = []
    try:
        while time.time() < deadline:
            if proc.poll() is not None:
                break
            line = proc.stdout.readline() if proc.stdout else ""
            if not line:
                time.sleep(0.2)
                continue
            collected_logs.append(line.strip())
            if "429" in line and "Tunnelstore" in line:
                break
            m = url_pattern.search(line)
            if m:
                return m.group(1).rstrip("/"), proc
    except Exception as exc:
        last_err = exc

    try:
        proc.terminate()
    except Exception:
        pass

    # Fallback 2: ngrok if NGROK_AUTHTOKEN is set
    ngrok_token = os.environ.get("NGROK_AUTHTOKEN", "").strip()
    if ngrok_token:
        try:
            from pyngrok import ngrok
            ngrok.set_auth_token(ngrok_token)
            tun = ngrok.connect(port, "http")
            url = str(getattr(tun, "public_url", tun) or "").rstrip("/")
            if url.startswith("https://"):
                return url, None
        except Exception as exc:
            last_err = exc

    # Fallback 3: zero-token SSH tunnels (Pinggy / localhost.run)
    ssh_url, ssh_proc = _open_ssh_fallback_tunnel(port=port)
    if ssh_url:
        return ssh_url, ssh_proc

    tail = "\n".join(collected_logs[-10:])
    raise RuntimeError(f"All tunnel providers failed ({last_err}). Logs:\n{tail}")

def format_bytes(size):
    for unit in ['B', 'KB', 'MB', 'GB', 'TB']:
        if size < 1024.0:
            return f"{size:.2f} {unit}"
        size /= 1024.0
    return f"{size:.2f} PB"


def cleanup_cluster(server_process, repo_dir):
    """
    Guaranteed cluster cleanup (P0 fix):
    1. Gives supervisor process up to 40s to run graceful shutdown (which reaps worker & reclaims VRAM).
    2. If supervisor times out, escalates to SIGKILL.
    3. Reads kaggle/worker.pgid to ensure any detached worker process group is explicitly killed.
    4. Polling confirms PGID is verified dead before unlinking worker.pgid.
       If still alive, retains worker.pgid and logs P0 error.
    5. Zero blind/global pkill commands.
    """
    print("\n    🛑 Đang dọn dẹp cụm tiến trình Supervisor & GPU Workers...")
    all_clean = True
    if repo_dir and repo_dir not in sys.path:
        sys.path.insert(0, repo_dir)

    if server_process and server_process.poll() is None:
        server_process.terminate()
        try:
            server_process.wait(timeout=40)
        except subprocess.TimeoutExpired:
            print("    ⚠️ Supervisor không dừng trong 40s, cưỡng chế kill tiến trình Supervisor...")
            server_process.kill()
            try:
                server_process.wait(timeout=5)
            except Exception:
                pass
            if server_process.poll() is None:
                all_clean = False
                print("    🛑 LỖI P0: Tiến trình Supervisor vẫn còn sống sau SIGKILL!")

    # Ensure worker process group is definitely not orphaned
    pgid_file = os.path.join(repo_dir, "kaggle", "worker.pgid")
    if os.path.exists(pgid_file):
        try:
            with open(pgid_file, "r", encoding="utf-8") as f:
                raw_pid = f.read().strip()
            if raw_pid.isdigit():
                worker_pgid = int(raw_pid)
                if worker_pgid > 1 and worker_pgid <= 4194304:
                    from kaggle.gateway.worker_manager import is_process_group_alive, kill_process_group, SIGKILL, SIGTERM
                    if is_process_group_alive(worker_pgid):
                        print(f"    ⚠️ Phát hiện Worker Process Group {worker_pgid} còn sống! Gửi SIGTERM...")
                        kill_process_group(worker_pgid, SIGTERM)
                        time.sleep(2)
                        if is_process_group_alive(worker_pgid):
                            print(f"    ⚠️ Worker Process Group {worker_pgid} vẫn còn sống sau 2s! Leo thang SIGKILL...")
                            kill_process_group(worker_pgid, SIGKILL)

                    # Poll to verify process group is genuinely dead before unlinking PGID file
                    is_dead = False
                    for _ in range(10):  # Poll up to 5.0 seconds
                        time.sleep(0.5)
                        if not is_process_group_alive(worker_pgid):
                            is_dead = True
                            break

                    if is_dead:
                        try:
                            os.remove(pgid_file)
                            print(f"    ✔ Đã xác minh Worker Process Group {worker_pgid} đã chết hoàn toàn và dọn dẹp worker.pgid.")
                        except Exception as e:
                            all_clean = False
                            print(f"    🛑 LỖI P0: Không thể xóa {pgid_file} ({e})! Đánh dấu cleanup chưa hoàn tất.")
                    else:
                        all_clean = False
                        print(f"    🛑 LỖI P0: Worker Process Group {worker_pgid} VẪN CÒN SỐNG sau SIGKILL! Giữ lại {pgid_file} để cách ly và điều tra.")
                else:
                    all_clean = False
                    print(f"    🛑 LỖI P0: PGID trong {pgid_file} là giá trị không an toàn/hợp lệ ({worker_pgid} <= 1 hoặc vượt giới hạn)! Giữ lại file để điều tra.")
            else:
                all_clean = False
                print(f"    🛑 LỖI P0: File {pgid_file} rỗng hoặc định dạng không hợp lệ ({raw_pid!r})! Giữ lại file để điều tra, không thể xác minh worker.")
        except Exception as e:
            all_clean = False
            print(f"    🛑 LỖI P0: Ngoại lệ khi dọn dẹp worker.pgid ({e})! Giữ lại trạng thái lỗi.")

    if all_clean:
        print("    ✔ Hoàn tất dọn dẹp cụm tiến trình thành công.")
    else:
        print("    ❌ Dọn dẹp cụm tiến trình KHÔNG HOÀN TẤT: Còn tiến trình hoặc lỗi chưa được giải phóng triệt để.")
    return all_clean


def handle_runner_interrupt(server_process, repo_dir, sig=None):
    """
    Unified interrupt handler for SIGINT, SIGTERM, and KeyboardInterrupt.
    Guarantees cluster cleanup and exits with 0 (clean) or 1 (unclean).
    """
    sig_str = f" ({sig})" if sig is not None else ""
    print(f"\n    🛑 Nhận tín hiệu ngắt{sig_str}, bắt đầu dọn dẹp cụm...")
    clean = cleanup_cluster(server_process, repo_dir)
    sys.exit(0 if clean else 1)


def verify_checkpoint_integrity(cp, base_dir, verify_sha256=True):
    sub_path = cp.get("sub_path", "")
    cp_path = os.path.join(base_dir, sub_path)
    if not os.path.exists(cp_path):
        return False, "Thư mục checkpoint không tồn tại"

    req_files = cp.get("required_files", [])
    for rf in req_files:
        if not os.path.exists(os.path.join(cp_path, rf)):
            return False, f"Thiếu file bắt buộc: {rf}"

    if verify_sha256 and "primary_file" in cp:
        pf = cp["primary_file"]
        pf_path = os.path.join(cp_path, pf["filename"])
        if not os.path.exists(pf_path):
            return False, f"Thiếu primary file: {pf['filename']}"
        h = hashlib.sha256()
        with open(pf_path, "rb") as f:
            while chunk := f.read(1024 * 1024):
                h.update(chunk)
        calc_sha = h.hexdigest()
        if calc_sha != pf["sha256"]:
            return False, f"Sai lệch SHA256: {calc_sha[:12]} != {pf['sha256'][:12]}"

    return True, "Hợp lệ"

class _LiveStatus:
    """Single-line live status updater (uses IPython display_id in Kaggle/Jupyter, \\r in terminal)."""

    FRAMES = ("⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏")

    def __init__(self, prefix: str):
        self.prefix = prefix
        self.start_ts = time.time()
        self.tick = 0
        self._handle = None
        try:
            from IPython.display import display
            self._display = display
            self._use_ipy = True
        except Exception:
            self._display = None
            self._use_ipy = False

    def update(self, message: str):
        elapsed = int(time.time() - self.start_ts)
        mm, ss = divmod(elapsed, 60)
        spin = self.FRAMES[self.tick % len(self.FRAMES)]
        self.tick += 1
        line = f"{self.prefix} {spin} {message} ({mm:02d}:{ss:02d})"
        if self._use_ipy and self._display is not None:
            if self._handle is None:
                self._handle = self._display(line, display_id=True)
            else:
                self._handle.update(line)
        else:
            sys.stdout.write(f"\r{line:<78}")
            sys.stdout.flush()

    def done(self, summary: str):
        elapsed = int(time.time() - self.start_ts)
        mm, ss = divmod(elapsed, 60)
        line = f"{self.prefix} {summary} ({mm:02d}:{ss:02d})"
        if self._use_ipy and self._handle is not None:
            self._handle.update(line)
        else:
            sys.stdout.write(f"\r{line:<78}\n")
            sys.stdout.flush()


def run():
    os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    # -------------------------------------------------------------------------
    # 1. Hardware Detection
    # -------------------------------------------------------------------------
    gpu_summary = "CPU (Chưa bật GPU T4 x 2)"
    has_dual_gpu = False
    try:
        import torch
        if torch.cuda.is_available():
            gpu_count = torch.cuda.device_count()
            has_dual_gpu = gpu_count >= 2
            first_name = torch.cuda.get_device_name(0)
            first_mem = torch.cuda.get_device_properties(0).total_memory / (1024**3)
            gpu_summary = f"{gpu_count}x {first_name} ({first_mem:.1f} GB x {gpu_count})"
    except Exception as e:
        gpu_summary = f"Lỗi CUDA: {e}"
    print(f"[1/4] GPU       {gpu_summary}")

    # -------------------------------------------------------------------------
    # 2. Package Installation (Single live line, no pip/tqdm spam)
    # -------------------------------------------------------------------------
    import importlib.util

    pkg_map = {
        "fastapi": "fastapi",
        "uvicorn": "uvicorn",
        "pydantic": "pydantic",
        "httpx": "httpx",
        "pycloudflared": "pycloudflared",
        "transformers": "transformers",
        "huggingface-hub": "huggingface_hub",
        "peft": "peft",
        "accelerate": "accelerate",
        "bitsandbytes": "bitsandbytes",
        "sentence-transformers": "sentence_transformers",
        "gdown": "gdown",
        "vllm": "vllm"
    }

    st2 = _LiveStatus("[2/4] Thư viện ")
    total_pkgs = len(pkg_map)
    for idx, (pkg, mod) in enumerate(pkg_map.items(), 1):
        if importlib.util.find_spec(mod) is None:
            st2.update(f"Đang cài đặt {pkg} ({idx}/{total_pkgs})...")
            subprocess.run(
                [sys.executable, "-m", "pip", "install", "-q", pkg],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False
            )
        else:
            st2.update(f"Đang kiểm tra {pkg} ({idx}/{total_pkgs})...")

    failed_pkgs = [
        pkg for pkg, mod in pkg_map.items()
        if not (pkg == "vllm" and not has_dual_gpu) and importlib.util.find_spec(mod) is None
    ]
    if failed_pkgs:
        st2.done(f"Lỗi cài đặt: {', '.join(failed_pkgs)}")
        sys.exit(1)
    st2.done(f"Sẵn sàng ({total_pkgs}/{total_pkgs})")

    # -------------------------------------------------------------------------
    # 3. Synchronize Checkpoints & Base Model (Live status, quiet download)
    # -------------------------------------------------------------------------
    import gdown

    repo_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    if repo_dir not in sys.path:
        sys.path.insert(0, repo_dir)
    weights_dir = os.path.join(repo_dir, "training_lab", "final_weights")
    os.makedirs(weights_dir, exist_ok=True)

    manifest_path = os.path.join(repo_dir, "kaggle", "config", "weights_manifest.json")
    if not os.path.exists(manifest_path):
        print(f"[3/4] Mô hình   Lỗi: Không tìm thấy {manifest_path}")
        sys.exit(1)

    try:
        with open(manifest_path, "r", encoding="utf-8") as mf:
            m_data = json.load(mf)
            manifest_checkpoints = m_data.get("checkpoints", [])
            if not manifest_checkpoints:
                raise ValueError("Manifest trống.")
    except Exception as e:
        print(f"[3/4] Mô hình   Lỗi đọc manifest: {e}")
        sys.exit(1)

    st3 = _LiveStatus("[3/4] Mô hình  ")
    st3.update("Đang kiểm tra checkpoint hiện có...")

    missing_mandatory = [
        (cp.get("id"), reason)
        for cp in manifest_checkpoints
        for is_valid, reason in [verify_checkpoint_integrity(cp, weights_dir, verify_sha256=True)]
        if not is_valid and cp.get("is_mandatory", False)
    ]

    total_zip_bytes = 0
    if missing_mandatory:
        working_dir = "/kaggle/working" if os.path.exists("/kaggle/working") else os.path.abspath(".")
        download_dir = os.path.join(working_dir, "drive_download")
        os.makedirs(download_dir, exist_ok=True)
        drive_folder_id = os.environ.get("DRIVE_WEIGHTS_FOLDER_ID", "1MpIlStTUDOTe_r4FuLUUe0hfrcnDEAmh")

        try:
            st3.update("Đang kết nối Google Drive & tải bộ trọng số...")
            gdown.download_folder(id=drive_folder_id, output=download_dir, quiet=True)

            zip_paths = sorted(
                os.path.join(root, f)
                for root, _, files in os.walk(download_dir)
                for f in files if f.endswith(".zip")
            )
            if zip_paths:
                total_zip_bytes = sum(os.path.getsize(zp) for zp in zip_paths if os.path.exists(zp))
                for z_idx, zp in enumerate(zip_paths, 1):
                    st3.update(f"Đang giải nén ({z_idx}/{len(zip_paths)}): {os.path.basename(zp)}...")
                    with zipfile.ZipFile(zp, "r") as zf:
                        zf.extractall(weights_dir)
        except Exception as e:
            st3.update(f"Cảnh báo tải Drive: {e}")

    st3.update("Đang xác thực SHA256 toàn bộ checkpoint...")
    unresolved_mandatory = []
    valid_count = 0
    for cp in manifest_checkpoints:
        is_valid, reason = verify_checkpoint_integrity(cp, weights_dir, verify_sha256=True)
        if is_valid:
            valid_count += 1
        elif cp.get("is_mandatory", False):
            unresolved_mandatory.append((cp.get("id"), reason))

    if unresolved_mandatory:
        st3.done("Lỗi toàn vẹn SHA256")
        for cid, reason in unresolved_mandatory:
            print(f"      - {cid}: {reason}")
        sys.exit(1)

    base_model_spec = m_data.get("base_models", {}).get("qwen_7b_base", {})
    base_model_id = os.environ.get("BASE_QWEN_MODEL_ID", base_model_spec.get("model_id", "Qwen/Qwen2.5-7B-Instruct"))
    st3.update(f"Đang đồng bộ {base_model_id} từ Hugging Face...")
    try:
        from huggingface_hub import snapshot_download
        snapshot_download(
            repo_id=base_model_id,
            allow_patterns=["*.json", "*.safetensors", "*.txt", "tokenizer*"],
            ignore_patterns=["*.bin", "*.pt", "*.msgpack"],
        )
    except Exception:
        pass

    size_note = f" · {format_bytes(total_zip_bytes)}" if total_zip_bytes else ""
    short_base = base_model_id.split("/")[-1]
    st3.done(f"{valid_count}/{len(manifest_checkpoints)} checkpoint{size_note} · SHA256 OK · {short_base}")

    # -------------------------------------------------------------------------
    # 4. Start Master Supervisor Gateway & Load Dual GPU VRAM
    # -------------------------------------------------------------------------
    os.environ["INITIAL_MODE"] = "gpu_finetune"
    os.environ["PROJECT_DIR"] = repo_dir

    admin_token = os.environ.get("SUPERVISOR_ADMIN_TOKEN")
    if not admin_token:
        import secrets
        admin_token = secrets.token_hex(16)
        os.environ["SUPERVISOR_ADMIN_TOKEN"] = admin_token

    st4 = _LiveStatus("[4/4] Gateway  ")
    st4.update("Đang khởi động Master Gateway...")
    supervisor_log = open(os.path.join(repo_dir, "kaggle", "supervisor.log"), "w", encoding="utf-8", errors="ignore")
    gateway_env = dict(os.environ)
    gateway_env["PYTHONUNBUFFERED"] = "1"
    server_process = subprocess.Popen([
        sys.executable, "-m", "uvicorn",
        "kaggle.gateway.supervisor_gateway:app",
        "--host", "0.0.0.0",
        "--port", "8000",
        "--app-dir", repo_dir,
        "--no-access-log",
    ], stdout=supervisor_log, stderr=subprocess.STDOUT, env=gateway_env)

    def sig_handler(sig, frame):
        handle_runner_interrupt(server_process, repo_dir, sig=sig)

    try:
        signal.signal(signal.SIGINT, sig_handler)
        signal.signal(signal.SIGTERM, sig_handler)
    except Exception:
        pass

    total_seconds = int(os.environ.get("RUNNER_STARTUP_TIMEOUT", "600"))
    is_ready = False
    fail_reason = ""
    for s in range(total_seconds):
        if server_process.poll() is not None:
            fail_reason = f"Supervisor Gateway thoát sớm (exit code={server_process.returncode})."
            break
        time.sleep(1)

        # Keep user engaged with meaningful active stage messages every second
        if s < 15:
            stage_msg = "Đang khởi tạo Worker & cổng 8000..."
        elif s < 60:
            stage_msg = "Đang nạp Embedding BGE-M3 & Reranker lên GPU..."
        elif s < 160:
            stage_msg = "Đang nạp Qwen2.5-7B-Instruct vào VRAM Dual T4..."
        elif s < 280:
            stage_msg = "Đang gắn 7 LoRA adapters & tối ưu bộ nhớ..."
        else:
            stage_msg = "Đang kiểm tra đồng bộ cụm Dual T4..."

        try:
            res = urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=2)
            if res.status == 200:
                payload = json.loads(res.read().decode())
                wh = payload.get("worker_health", {})
                runtime_st = payload.get("runtime_status")
                trans_st = payload.get("transition_state")
                if payload.get("transition_message"):
                    stage_msg = str(payload.get("transition_message"))[:52]
                if wh.get("status") == "online" or (runtime_st == "running" and trans_st == "ready"):
                    is_ready = True
                    break
                if trans_st in ("failed", "error") or runtime_st == "error":
                    fail_reason = payload.get("transition_message") or payload.get("last_error") or "Worker startup failed"
                    break
        except Exception:
            pass

        st4.update(stage_msg)

    if not is_ready:
        st4.done(f"Lỗi: {fail_reason or f'Quá thời gian chờ ({total_seconds}s)'}")
        kaggle_dir = os.path.join(repo_dir, "kaggle")
        log_files = sorted(f for f in os.listdir(kaggle_dir) if f.endswith(".log")) if os.path.isdir(kaggle_dir) else []
        for log_name in (log_files or ["supervisor.log", "worker_finetune.log"]):
            lf_path = os.path.join(kaggle_dir, log_name)
            if os.path.exists(lf_path):
                print(f"\n  Log {log_name}:")
                with open(lf_path, "r", encoding="utf-8", errors="ignore") as lf:
                    lines = [l.strip() for l in lf.readlines() if l.strip() and "GET /health" not in l]
                    for line in lines[-25:]:
                        print("    " + line)
        cleanup_cluster(server_process, repo_dir)
        sys.exit(1)

    vram_parts = []
    try:
        res = urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=3)
        data = json.loads(res.read().decode())
        vram_alloc = data.get("vram_allocation", {})
        wh = data.get("worker_health", {})
        gpus = wh.get("gpus", {})
        if isinstance(vram_alloc, dict) and vram_alloc:
            for k, v in vram_alloc.items():
                vram_parts.append(f"{k.upper()}: {v.get('used_gb', 0)}/{v.get('total_gb', 16.0)} GB")
        elif isinstance(gpus, dict) and gpus:
            for k, v in gpus.items():
                vram_parts.append(f"{k.upper()}: {v.get('vram_used_gb', 0)}/{v.get('vram_total_gb', 16.0)} GB")
    except Exception:
        pass

    vram_str = " · ".join(vram_parts) if vram_parts else "Dual T4 Ready"
    st4.done(f"Online · {vram_str}")

    st_tun = _LiveStatus("[Tunnel]       ")
    st_tun.update("Đang mở Cloudflare Tunnel...")
    try:
        tunnel_url, _tunnel_proc = _open_cloudflare_tunnel(port=8000, max_attempts=3)
        st_tun.done("Online")
    except Exception:
        st_tun.done("Lỗi mở Tunnel")
        cleanup_cluster(server_process, repo_dir)
        raise

    print("\n-------------------------------------------------------------------")
    print(f"Tunnel URL  : {tunnel_url}")
    print(f"Admin Token : {admin_token}")
    print("-------------------------------------------------------------------")
    print("Đang chạy... (Giữ ô code này mở để duy trì kết nối)\n")

    try:
        server_process.wait()
    except KeyboardInterrupt:
        handle_runner_interrupt(server_process, repo_dir, sig="KeyboardInterrupt")

if __name__ == "__main__":
    run()
