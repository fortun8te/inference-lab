import contextlib
import itertools
import io
import json
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import tempfile
import threading
import re
import unittest
from unittest.mock import patch
import sweep


class FakeServer:
    def __init__(self, name, bad=False): self.name=name;self.bad=bad
    def chat(self,prompt,*args,**kwargs):
        codes=re.findall(r'The secret code number \d+ is ([A-Z0-9]{8})\.',prompt)
        return {'prompt_tokens':2048,'text':'bad' if self.bad else ' '.join(codes),'finish_reason':'stop',
                'completion_tokens':10,'ttft':1,'first_answer_s':1,'wall':2}


def record(server,jobs,context,seconds_a=2,seconds_b=1,bad=False,mismatch=False):
    return dict(correct=not bad,seconds=seconds_a if server.name=='A' else seconds_b,
                rows=[dict(correct=not bad,context_ok=True,prompt_tokens=context-100+(1 if mismatch and server.name=='B' else 0)) for _ in jobs])


class SweepTests(unittest.TestCase):
    def run_screen(self, fn, lanes=2):
        with patch('sweep.batch',side_effect=fn) as batch:
            r=sweep.screen({k:FakeServer(k) for k in 'AB'},[4096],[lanes],nonce_factory=itertools.count(100).__next__)
            return r,batch.call_args_list

    def test_winner_gets_second_round_with_matched_unique_prompts(self):
        r,calls=self.run_screen(record)
        self.assertEqual(r['cells'][0]['verdict'],'candidate');self.assertEqual(len(calls),8)
        self.assertEqual([x.args[0].name for x in calls],list('ABBAABBA'))
        for i in range(0,8,2): self.assertEqual(calls[i].args[1],calls[i+1].args[1])
        self.assertNotEqual(calls[0].args[1],calls[4].args[1])

    def test_comparison_counts_tasks_not_batches(self):
        for lanes in (1, 4):
            with self.subTest(lanes=lanes):
                r, calls = self.run_screen(record, lanes=lanes)
                comparison = r['cells'][0]['comparison']
                self.assertEqual(comparison['tasks_min_a'], 30 * lanes)
                self.assertEqual(comparison['tasks_min_b'], 60 * lanes)
                self.assertEqual(comparison['paired_gain_pct'], [100] * 4)
                self.assertEqual(comparison['verdict'], 'candidate')
                self.assertEqual(len(calls), 8)

    def test_flat_screen_skips_second_round(self):
        r,calls=self.run_screen(lambda *args:record(*args,seconds_b=2))
        self.assertEqual(r['cells'][0]['verdict'],'screen-only');self.assertEqual(len(calls),4)

    def test_failed_quality_stops_early(self):
        r,calls=self.run_screen(lambda *args:record(*args,bad=True))
        self.assertEqual(r['status'],'stopped-on-invalid-evidence');self.assertEqual(len(calls),1)

    def test_token_count_mismatch_rejects_pair(self):
        r,calls=self.run_screen(lambda *args:record(*args,mismatch=True))
        self.assertEqual(r['cells'][0]['verdict'],'token-count-mismatch');self.assertEqual(len(calls),2)

    def test_cli_writes_new_receipt_using_only_loopback(self):
        class Handler(BaseHTTPRequestHandler):
            def log_message(self,*args): pass
            def do_GET(self):
                payload=json.dumps({'data':[{'id':'fake'}]}).encode()
                self.send_response(200);self.send_header('Content-Type','application/json');self.end_headers();self.wfile.write(payload)
            def do_POST(self):
                data=json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                prompt=data['messages'][0]['content']
                codes=re.findall(r'The secret code number \d+ is ([A-Z0-9]{8})\.',prompt)
                events=[{'choices':[{'index':0,'delta':{'content':' '.join(codes)}}]},
                        {'choices':[{'index':0,'delta':{},'finish_reason':'stop'}]},
                        {'choices':[],'usage':{'prompt_tokens':int(len(prompt.split())*1.6),'completion_tokens':10}},'[DONE]']
                self.send_response(200);self.send_header('Content-Type','text/event-stream');self.end_headers()
                for event in events:
                    body=event if isinstance(event,str) else json.dumps(event)
                    self.wfile.write(('data: '+body+'\n\n').encode());self.wfile.flush()
        servers=[ThreadingHTTPServer(('127.0.0.1',0),Handler) for _ in range(2)]
        threads=[threading.Thread(target=x.serve_forever,daemon=True) for x in servers]
        for t in threads:t.start()
        try:
            with tempfile.TemporaryDirectory() as d:
                root=Path(d);cfgs=[]
                for i,s in enumerate(servers):
                    path=root/f'{i}.json';path.write_text(json.dumps(dict(name=str(i),model='fake',model_revision='r',tokenizer='t',engine=str(i),machine=str(i),dedicated=True,base_url=f'http://127.0.0.1:{s.server_port}')));cfgs.append(str(path))
                receipt=root/'receipt.json';args=[*cfgs,'--lanes','2','--receipt',str(receipt)]
                with contextlib.redirect_stdout(io.StringIO()),contextlib.redirect_stderr(io.StringIO()):
                    self.assertEqual(sweep.main(args),0);before=receipt.read_bytes();self.assertEqual(sweep.main(args),2)
                self.assertEqual(receipt.read_bytes(),before)
                self.assertEqual(json.loads(before)['status'],'screen-completed')
        finally:
            for s in servers:s.shutdown();s.server_close()
            for t in threads:t.join(timeout=3)

    def test_zero_resolution_is_not_a_valid_timing(self):
        jobs=sweep.make_jobs(4096,1,1.0,12)
        with patch('sweep.time.perf_counter',return_value=10):
            r=sweep.batch(FakeServer('A'),jobs,2048+96)
        self.assertFalse(r['correct']);self.assertIsNone(r['seconds']);self.assertIsNone(r['aggregate_tokens_per_s'])

    def test_out_of_context_and_wrong_outputs_fail(self):
        jobs=sweep.make_jobs(4096,2,1.0,12)
        # Fake reports only 2048 tokens: below 80% of 4096.
        self.assertFalse(sweep.batch(FakeServer('A'),jobs,4096)['correct'])
        self.assertFalse(sweep.batch(FakeServer('B',bad=True),jobs,2048+96)['correct'])


if __name__=='__main__': unittest.main()
