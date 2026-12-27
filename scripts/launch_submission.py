"""Start the installed demo on two free loopback ports. No asset provisioning."""
import argparse
import os
from pathlib import Path
import runpy
import shutil
import socket
import subprocess
import sys
import time
from urllib.request import build_opener, ProxyHandler

ROOT = Path(__file__).resolve().parents[1]
API = ROOT / "apps/api"
WEB = ROOT / "apps/web"
HOST = "127.0.0.1"


def port(value):
    number = int(value)
    if not 1024 <= number <= 65535:
        raise argparse.ArgumentTypeError("Choose a port between 1024 and 65535.")
    return number


def check_ports(web, api):
    if web == api:
        raise SystemExit("Select distinct web and API ports.")
    for number in (web, api):
        try:
            with socket.socket() as probe:
                probe.bind((HOST, number))
        except OSError as exc:
            raise SystemExit(f"Port {number} unavailable. No existing service was stopped.") from exc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--web-port", type=port, default=3000)
    parser.add_argument("--api-port", type=port, default=8000)
    parser.add_argument("--no-open", action="store_true", help="Do not open a browser")
    parser.add_argument("--check", action="store_true", help="Check ports, dependencies and private evidence only")
    args = parser.parse_args()
    check_ports(args.web_port, args.api_port)
    node = shutil.which("node")
    next_cli = ROOT / "node_modules/next/dist/bin/next"
    if not node or not next_cli.is_file():
        raise SystemExit("Install Node and run npm ci in the project root.")
    web_url = f"http://{HOST}:{args.web_port}"
    api_url = f"http://{HOST}:{args.api_port}"
    os.environ.update(SADA_API_ORIGIN=api_url, SADA_DEMO_WEB_PORT=str(args.web_port),
                      SADA_DEMO_API_PORT=str(args.api_port),
                      SADA_DATABASE_PATH=f"data/submission-{args.api_port}.sqlite3",
                      NEXT_TELEMETRY_DISABLED="1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    if args.check:
        return subprocess.run([sys.executable, "-m", "scripts.demo", "--check"], cwd=API).returncode

    # Next embeds the chosen API origin at build time. A stale build could
    # otherwise route this copy's uploads to a different local deployment.
    subprocess.run([node, str(next_cli), "build"], cwd=WEB, check=True)
    check_ports(args.web_port, args.api_port)
    web = subprocess.Popen([node, str(next_cli), "start", "--hostname", HOST,
                            "--port", str(args.web_port)], cwd=WEB)
    try:
        local = build_opener(ProxyHandler({}))
        for _ in range(80):
            if web.poll() is not None:
                raise SystemExit("The web server exited during startup.")
            try:
                with local.open(web_url+"/nlp", timeout=2) as page:
                    if page.status == 200 and b"NLP Explorer" in page.read():
                        break
            except OSError:
                pass
            time.sleep(.25)
        else:
            raise SystemExit("Timed out waiting for NLP Explorer.")
        print(f"SADA Shield  {web_url}/nlp  |  API  {api_url}  |  Ctrl+C to finish", flush=True)
        os.chdir(API)
        sys.path.insert(0, str(API))
        sys.argv = ["scripts.demo", "--warm"] + ([] if args.no_open else ["--open"])
        runpy.run_module("scripts.demo", run_name="__main__")
    finally:
        # Ownership comes from the child handle, never from a name or port.
        if web.poll() is None:
            web.terminate()
        web.wait(timeout=15)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
