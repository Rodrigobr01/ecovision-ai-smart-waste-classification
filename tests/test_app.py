import unittest,tempfile
from pathlib import Path
from io import BytesIO
from fastapi.testclient import TestClient
from PIL import Image
import app
class TestPrototype(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.old=app.DB;app.DB=Path(self.tmp.name)/'test.db'
        self.client=TestClient(app.app)
    def tearDown(self):
        app.DB=self.old;self.tmp.cleanup()
    def test_health(self): self.assertTrue(self.client.get('/api/health').json()['model_ready'])
    def test_home(self): self.assertIn('EcoVision AI',self.client.get('/').text)
    def test_examples(self):
        for label in ('glass','metal','organic','paper','plastic','reject'):
            with self.subTest(label=label):
                r=self.client.post('/api/demo/'+label);self.assertEqual(r.status_code,200);self.assertEqual(r.json()['label'],label)
    def test_simulation_only(self):
        d=self.client.post('/api/demo/plastic').json();self.assertFalse(d['actuator']['physical_output']);self.assertEqual(d['mode'],'synthetic_demo')
    def test_invalid_demo(self): self.assertEqual(self.client.post('/api/demo/banana').status_code,404)
    def test_bad_image(self): self.assertEqual(self.client.post('/api/classify',files={'file':('bad.png',b'not an image','image/png')}).status_code,400)
    def test_large_image(self): self.assertEqual(self.client.post('/api/classify',files={'file':('big.png',b'x'*(5*1024*1024+1),'image/png')}).status_code,413)
    def test_upload(self):
        with open(app.ROOT/'examples/glass.png','rb') as f:r=self.client.post('/api/classify',files={'file':('glass.png',f,'image/png')})
        self.assertEqual(r.json()['label'],'glass')
    def test_history(self):
        self.client.post('/api/demo/paper');self.assertEqual(self.client.get('/api/history').json()['counts'],{'paper':1})
    def test_metrics(self):
        m=self.client.get('/api/metrics').json();self.assertEqual(m['train']+m['test'],m['samples']);self.assertEqual(m['mode'],'synthetic_demo')
    def test_unknown(self):
        b=BytesIO();Image.new('RGB',(128,128),(255,0,255)).save(b,format='PNG')
        result=self.client.post('/api/classify',files={'file':('unknown.png',b.getvalue(),'image/png')}).json()
        self.assertEqual(result['label'],'unknown');self.assertEqual(result['actuator']['command'],'MANUAL_REVIEW')
if __name__=='__main__':unittest.main()
