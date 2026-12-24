import contextlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import threading
import io
import itertools
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import bench


class FakeStream:
    def __init__(self, events):
        self.events = events
    def __enter__(self): return self
    def __exit__(self, *args): return False
    def __iter__(self):
        return iter(('data: '+(e if isinstance(e,str) else json.dumps(e))+'\n').encode() for e in self.events)


def choice(delta=None, reason=None, index=0):
    return {'choices':[{'index':index,'delta':delta or {},'finish_reason':reason}]}


def usage(p=12,c=3):
    return {'choices':[],'usage':{'prompt_tokens':p,'completion_tokens':c}}


class StreamTests(unittest.TestCase):
    def chat(self, events, **kwargs):
        s=bench.Server({'model':'fake'})
        with patch.object(s.opener,'open',return_value=FakeStream(events)), patch('bench.time.perf_counter',side_effect=itertools.count(0,0.01).__next__):
            return s.chat('test',16,**kwargs)

    def test_complete_reasoning_and_answer(self):
        r=self.chat([choice({'reasoning_content':'secret WRONG'}),choice({'content':'A'}),choice({'content':'B'}),choice(reason='stop'),usage(),'[DONE]'])
        self.assertEqual(r['text'],'AB')
        self.assertEqual(r['reasoning'],'secret WRONG')
        self.assertGreaterEqual(r['first_answer_s'],r['ttft'])
        self.assertEqual(r['completion_tokens'],3)
        self.assertGreater(r['decode'],0)

    def test_reject_incomplete_and_error_streams(self):
        valid=[choice({'content':'A'}),choice(reason='stop'),usage(),'[DONE]']
        for events in [valid[:-1], [valid[0],valid[2],valid[3]], [valid[0],valid[1],valid[3]],
                       [valid[0],valid[1],usage(c=0),'[DONE]'], [valid[0],valid[1],usage(p=True),'[DONE]'],
                       [choice({'reasoning':'A'}),choice(reason='stop'),usage(),'[DONE]'],
                       [{'error':{'message':'aborted'}}], [choice({'content':'A'},index=1),*valid[1:]],
                       [valid[0],choice(reason='content_filter'),usage(),'[DONE]']]:
            with self.subTest(events=events), self.assertRaises(bench.BenchmarkEvidenceError): self.chat(events)

    def test_prefill_can_be_reasoning_only_but_not_ordinary_run(self):
        r=self.chat([choice({'reasoning':'A'}),choice(reason='length'),usage(c=1),'[DONE]'],require_answer=False)
        self.assertIsNone(r['first_answer_s']);self.assertIsNone(r['decode'])

    def test_refuse_nonlocal_or_overridden_controls(self):
        with self.assertRaises(ValueError): bench.Server({'model':'fake','base_url':'https://example.com'})
        with self.assertRaises(ValueError): bench.Server({'model':'fake','extra_body':{'stream':False}}).chat('test',1)

    def test_exact_retrieval(self):
        self.assertTrue(bench.retrieval_correct('A12, B23',['A12','B23']))
        for text in ['A12 B23 X','B23 A12','XA12 B23','A12','A12 B23 B23']:
            self.assertFalse(bench.retrieval_correct(text,['A12','B23']))

    def test_real_loopback_stream_and_truncation(self):
        events=[choice({'content':'ready'}),choice(reason='stop'),usage(c=1),'[DONE]']
        class Handler(BaseHTTPRequestHandler):
            def log_message(self,*args): pass
            def do_POST(self):
                self.rfile.read(int(self.headers['Content-Length']))
                self.send_response(200);self.send_header('Content-Type','text/event-stream');self.end_headers()
                for event in events:
                    body=event if isinstance(event,str) else json.dumps(event)
                    self.wfile.write(('data: '+body+'\n\n').encode());self.wfile.flush()
        server=ThreadingHTTPServer(('127.0.0.1',0),Handler)
        worker=threading.Thread(target=server.serve_forever,daemon=True);worker.start()
        try:
            client=bench.Server({'model':'fake','base_url':f'http://127.0.0.1:{server.server_port}'})
            self.assertEqual(client.chat('test',8,timeout=3)['text'],'ready')
            events.pop()
            with self.assertRaises(bench.BenchmarkEvidenceError):client.chat('test',8,timeout=3)
        finally:server.shutdown();server.server_close();worker.join(timeout=3)

    def test_run_retains_failure_receipt(self):
        with tempfile.TemporaryDirectory() as d:
            old=os.getcwd();os.chdir(d)
            try:
                p=Path('worker.json');p.write_text(json.dumps({'name':'fake','model':'fake','concurrency':1,'prefill_lengths':[]}))
                with patch('bench.Server.healthy',return_value=True),patch('bench.Server.chat',side_effect=bench.BenchmarkEvidenceError('missing [DONE]')),patch('bench.on_ac',return_value=True),contextlib.redirect_stdout(io.StringIO()):
                    result=bench.run(p,reps=2)
                self.assertFalse(result['ok']);self.assertIn('REQ_FAIL',result['flags'])
                self.assertFalse(json.loads(Path('ledger.jsonl').read_text())['ok'])
            finally: os.chdir(old)


if __name__=='__main__': unittest.main()
