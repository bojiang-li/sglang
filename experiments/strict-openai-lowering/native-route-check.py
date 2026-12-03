"""Exercise the compiled router over loopback against a CPU SGLang engine."""
import contextlib
from http.client import HTTPConnection
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import signal
import subprocess
import threading
import time
from urllib.parse import urlsplit


folder = Path('/results')
model = 'Qwen3-0.6B'
paths = []
events = []
paths_lock = threading.Lock()
worker_port = 18710
observer_port = 18711
frontend_port = 18712


def call(port, route, body=None, timeout=40):
    conn = HTTPConnection('127.0.0.1', port, timeout=timeout)
    try:
        encoded = None if body is None else json.dumps(body).encode()
        conn.request('GET' if encoded is None else 'POST', route, encoded, {'Content-Type': 'application/json'})
        response = conn.getresponse()
        return response.status, dict(response.getheaders()), response.read()
    finally:
        conn.close()


class Observer(BaseHTTPRequestHandler):
    """The upstream address is fixed to one local engine in this container."""
    def handle_api(self):
        path = urlsplit(self.path).path
        data = self.rfile.read(int(self.headers.get('Content-Length', 0)))
        if self.command == 'POST' and path in {'/generate','/v1/chat/completions','/v1/completions'}:
            req = json.loads(data)
            with paths_lock:
                paths.append({'path': path, 'keys': sorted(req), 'stream': bool(req.get('stream'))})
        conn = HTTPConnection('127.0.0.1', worker_port, timeout=75)
        try:
            conn.request(self.command, self.path, data if self.command == 'POST' else None,
                         {'Content-Type': self.headers.get('Content-Type', 'application/json')})
            resp = conn.getresponse()
            out = resp.read()
            self.send_response(resp.status)
            self.send_header('Content-Type', resp.getheader('Content-Type','application/json'))
            self.send_header('Content-Length', str(len(out)))
            self.end_headers()
            self.wfile.write(out)
        finally:
            conn.close()

    do_POST = handle_api
    do_GET = handle_api

    def log_message(self, *_):
        pass


def wait_ready(port, route, proc=None, timeout=120):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if proc is not None and proc.poll() is not None:
            raise RuntimeError(f'{route} process exited with {proc.returncode}')
        try:
            if call(port, route, timeout=2)[0] == 200:
                return
        except OSError:
            pass
        time.sleep(.4)
    raise TimeoutError(route)


@contextlib.contextmanager
def router(label, binary, strict):
    with (folder / f'{label}.log').open('w') as log:
        args = ['/lab/' + binary, '--model-id', model, '--tokenizer-path', '/model/tokenizer.json',
                '--worker-urls', f'http://127.0.0.1:{observer_port}', '--policy', 'round_robin',
                '--host', '127.0.0.1', '--port', str(frontend_port), '--shutdown-drain-secs', '0']
        if strict:
            args.append('--strict-openai-lowering')
        p = subprocess.Popen(args, stdout=log, stderr=subprocess.STDOUT)
        try:
            wait_ready(frontend_port, '/readyz', p)
            yield
        finally:
            if p.poll() is None:
                p.send_signal(signal.SIGTERM)
            try:
                p.wait(timeout=10)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()


def run(label, name, route, req):
    start = len(paths)
    status, headers, raw = call(frontend_port, route, req, timeout=75)
    content = json.loads(raw) if not req.get('stream') else {'sse':raw.decode()}
    captured = list(paths[start:])
    record = {'mode':label, 'case':name, 'status':status, 'worker':captured,
              'code':headers.get('x-router-error-code'), 'output':content}
    events.append(record)
    (folder / 'routes.json').write_text(json.dumps(events, indent=2)+'\n')
    print(label, name, status, [r['path'] for r in captured], record['code'], flush=True)
    return record


def main():
    wait_ready(worker_port, '/health', timeout=180)
    server = ThreadingHTTPServer(('127.0.0.1', observer_port), Observer)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        completion = {'model':model, 'prompt':'One plus one equals', 'max_tokens':5,'temperature':0}
        chat = {'model':model, 'messages':[{'role':'user','content':'Say hello.'}], 'max_tokens':5, 'temperature':0}
        messages = {'model':model,'messages':chat['messages'],'max_tokens':5}
        responses = {'model':model,'input':'Say hello.', 'max_output_tokens':5}
        cases = [('completion','/v1/completions',completion),
                 ('completion_details','/v1/completions',{**completion,'return_cached_tokens_details':True}),
                 ('chat','/v1/chat/completions',chat), ('messages','/v1/messages',messages),
                 ('responses','/v1/responses',responses),
                 ('completion_stream','/v1/completions',{**completion,'stream':True})]
        by_mode = {}
        for label, binary, strict in [('upstream','upstream-router',False),('ordinary','candidate-router',False),('strict','candidate-router',True)]:
            with router(label, binary, strict):
                by_mode[label] = {case:run(label,case,route,req) for case,route,req in cases}
        for case, _, _ in cases:
            original, ordinary, strict = [by_mode[l][case] for l in ['upstream','ordinary','strict']]
            assert original['status'] == ordinary['status'] == 200, (case,original,ordinary)
            callbacks = [r['path'] for r in original['worker']]
            assert callbacks == [r['path'] for r in ordinary['worker']], case
            if callbacks == ['/generate']:
                assert strict['status'] == 200 and [r['path'] for r in strict['worker']] == ['/generate'], strict
                if case == 'completion':
                    assert len({r['output']['choices'][0]['text'] for r in [original,ordinary,strict]}) == 1
            else:
                assert strict['status'] == 400 and strict['worker'] == [], strict
        assert [r['path'] for r in by_mode['upstream']['completion']['worker']] == ['/generate']
        assert [r['path'] for r in by_mode['upstream']['completion_details']['worker']] == ['/v1/completions']
        print('All native router and CPU engine route assertions passed.', flush=True)
    finally:
        server.shutdown()
        server.server_close()


if __name__ == '__main__':
    main()
