from pathlib import Path
from io import BytesIO
from contextlib import contextmanager
import os, sqlite3, json, joblib
from PIL import Image, UnidentifiedImageError
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from model import predict
ROOT=Path(__file__).resolve().parent
DB=Path(os.getenv('ECOVISION_DB',str(ROOT/'events.db')))
PLAN={'glass':('Vidro','verde'),'metal':('Metal','amarelo'),'organic':('Orgânico','marrom'),'paper':('Papel','azul'),'plastic':('Plástico','vermelho'),'reject':('Rejeito','cinza'),'unknown':('Revisão manual','nenhum')}
app=FastAPI(title='EcoVision AI',version='1.0.0')
app.mount('/static',StaticFiles(directory=ROOT/'static'),name='static')
app.mount('/examples',StaticFiles(directory=ROOT/'examples'),name='examples')
Image.MAX_IMAGE_PIXELS=20_000_000
@contextmanager
def connection():
    with sqlite3.connect(DB) as con:
        con.execute('CREATE TABLE IF NOT EXISTS events(id INTEGER PRIMARY KEY, created TEXT DEFAULT CURRENT_TIMESTAMP, label TEXT, score REAL, mode TEXT)')
        yield con
def classify(data):
    if len(data)>5*1024*1024: raise HTTPException(413,'Imagem acima de 5 MB.')
    try:
        with Image.open(BytesIO(data)) as im:
            if im.format not in ('JPEG','PNG','WEBP') or im.width*im.height>20_000_000: raise ValueError()
            im.load()
            model_path=ROOT/'artifacts/model.joblib'
            if not model_path.exists(): raise HTTPException(503,'Execute python model.py primeiro.')
            result=predict(im,joblib.load(model_path))
    except (UnidentifiedImageError,ValueError,OSError,Image.DecompressionBombError,Image.DecompressionBombWarning):
        raise HTTPException(400,'Imagem inválida ou formato não suportado.')
    name,color=PLAN[result['label']]
    result.update(name=name,color=color,actuator={'mode':'simulation','command':'INDICATE_'+result['label'].upper() if result['accepted'] else 'MANUAL_REVIEW','physical_output':False})
    with connection() as con: con.execute('INSERT INTO events(label,score,mode) VALUES (?,?,?)',(result['label'],result['score'],result['mode']))
    return result
@app.get('/')
def home(): return FileResponse(ROOT/'static/index.html')
@app.get('/api/health')
def health(): return {'status':'ok','model_ready':(ROOT/'artifacts/model.joblib').exists(),'physical_output':False}
@app.post('/api/classify')
def upload(file:UploadFile=File(...)): return classify(file.file.read(5*1024*1024+1))
@app.post('/api/demo/{label}')
def demo(label:str):
    if label not in PLAN or label=='unknown': raise HTTPException(404,'Exemplo inexistente')
    return classify((ROOT/'examples'/f'{label}.png').read_bytes())
@app.get('/api/history')
def history():
    with connection() as con:
        rows=con.execute('SELECT created,label,score,mode FROM events ORDER BY id DESC LIMIT 100').fetchall()
        counts=con.execute('SELECT label,COUNT(*) FROM events GROUP BY label').fetchall()
    return {'events':[dict(zip(('created','label','score','mode'),r)) for r in rows],'counts':dict(counts)}
@app.get('/api/metrics')
def metrics(): return json.loads((ROOT/'artifacts/metrics.json').read_text())
