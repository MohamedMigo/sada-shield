"""Optional local projection view of nlp.py. Python stdlib only for HTTP."""
import argparse
import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from nlp import load_data, check_split, fit, explain

PAGE = Path(__file__).with_name("demo.html").read_bytes()


class LocalView(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass  # Never log transcript content.

    def reply(self, body, mime):
        self.send_response(200)
        self.send_header("Content-Type", mime + "; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Content-Security-Policy", "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; connect-src 'self'; frame-ancestors 'none'")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path != "/" or self.headers.get("Host") != "127.0.0.1:8765":
            return self.send_error(404)
        self.reply(PAGE.replace(b"__DATASET__", self.server.dataset), "text/html")

    def do_POST(self):
        if (self.path != "/score" or self.headers.get("Host") != "127.0.0.1:8765"
                or self.headers.get("Origin") != "http://127.0.0.1:8765"
                or self.headers.get_content_type() != "application/json"):
            return self.send_error(403)
        try:
            size = int(self.headers.get("Content-Length", 0))
            if not 1 <= size <= 40000:
                return self.send_error(413)
            text = json.loads(self.rfile.read(size))["text"]
            if not isinstance(text, str) or not text.strip() or len(text) > 6000:
                return self.send_error(400)
        except (KeyError, ValueError, TypeError):
            return self.send_error(400)
        data = [explain(model, text) for model in self.server.models]
        self.reply(json.dumps(data).encode(), "application/json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--aslc", action="store_true")
    source.add_argument("--saved", action="store_true", help="Use the existing application model without fitting")
    args = parser.parse_args()
    if args.saved:
        from verify_nlp import verify
        models = [verify()]
        dataset = b"Saved ASLC-448 v5 / 267 simulated training calls"
    else:
        train, test = load_data(args.aslc)
        check_split(train, test)
        dataset = b"ASLC-448 v5 / classroom refit" if args.aslc else b"Classroom experiment / 32 training examples"
        models = [fit(train, n) for n in (1, 2)]
    with HTTPServer(("127.0.0.1", 8765), LocalView) as server:
        server.dataset = dataset
        server.models = models
        print("Open http://127.0.0.1:8765/  |  Ctrl+C to stop", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
