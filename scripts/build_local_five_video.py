"""Five-minute silent presentation using local evidence and five sampled video IDs."""
from pathlib import Path
import ast
import hashlib
import json
import random
import shutil
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageOps

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'academic/video/cinco_videos_locales'
OUT.mkdir(parents=True,exist_ok=True)
BUILD=Path('/tmp/cv_local_five_build');BUILD.mkdir(exist_ok=True)
# Reuse the existing design helpers, not its movie-producing top-level statements.
source=(ROOT/'scripts/build_results_video.py').read_text()
helpers=source.split('\nS=json.loads',1)[0].replace("f'{i+1:02d} / 16'","f'{i+1:02d} / {COUNT}'")
ns={'__file__':str(ROOT/'scripts/build_results_video.py'),'COUNT':18}
exec(compile(helpers,'presentation_helpers','exec'),ns)
node=next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name=='render')
exec(compile(ast.Module(body=[node],type_ignores=[]),'presentation_layouts','exec'),ns)
base,text,font=ns['base'],ns['text'],ns['font']
BG,INK,TEAL,GRAY,NAVY=ns['BG'],ns['INK'],ns['TEAL'],ns['GRAY'],ns['NAVY']
W,H,FPS=1920,1080,15
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())

downloads=Path.home()/'Downloads'
inputs=OUT/'fuentes_locales';inputs.mkdir(exist_ok=True)
pool=[];source_files={}
for vid in [6,7,17,25,27,30]:
    p=downloads/f'video_{vid}.mp4'
    if not p.is_file():continue
    c=cv2.VideoCapture(str(p));expected=int(c.get(7));decoded=0
    while True:
        ok,_=c.read()
        if not ok:break
        decoded+=1
    c.release()
    if decoded and decoded==expected:pool.append(vid);source_files[vid]=p
canonical606=ROOT/'results/exploratory/dev_confidence_v1/review_dev_606.mp4'
pool.append(606);source_files[606]=canonical606
ids=sorted(random.Random(20261213).sample(sorted(pool),5))
assert ids==[17,25,27,30,606]
# Prefer the existing documented final-label review for the same sampled ID 17.
source_files[17]=ROOT/'results/exploratory/dev_confidence_v1/review_original_holdout_17.mp4'
protocol={'scope':'local files only','seed':20261213,'unit':'video ID, not filename or repeated exports',
          'eligible_population_ids':sorted(pool),'selected_ids':ids,'sampling':'random.Random(seed).sample(sorted(pool),5)',
          'selection_replacements':[],'duplicate_excluded':'Downloads/video_117.mp4 is byte-identical to Downloads/video_17.mp4',
          'scope_limit':'Random among seven complete local video IDs; not a representative draw from all hold-out videos.',
          'source_preference':'For selected IDs 17 and 606 use the existing documented three-stage review. No IDs replaced.',
          'checkpoint_limit':'The standalone MP4 exports 25, 27 and 30 lack verifiable checkpoint/run metadata. Do not assign them final-checkpoint provenance.',
          'new_training':False,'new_inference':False,'new_evaluation':False,'remote_data_used':False,'files':{}}
for vid in ids:
    src=source_files[vid];dst=inputs/f'video_{vid}.mp4'
    if dst.exists():assert sha(dst)==sha(src)
    else:shutil.copy2(src,dst)
    protocol['files'][str(vid)]={'original_local_path':str(src),'copy':str(dst.relative_to(OUT)),'sha256':sha(dst),
                               'provenance':'documented saved final-label review' if vid in (17,606) else 'local exported overlay; checkpoint not independently verified'}
    source_files[vid]=dst
(OUT/'seleccion_aleatoria.json').write_text(json.dumps(protocol,indent=2,ensure_ascii=False))

scenes=[]
def s(title,seconds,narration,old=None,vid=None,observed=None,interpretation=None):
    scenes.append(dict(title=title,seconds=seconds,narration=narration,old=old,vid=vid,observed=observed,interpretation=interpretation))
s('Resultados reales de percepción en video',10,'Voy a explicar qué se adaptó, cómo se evaluó y por qué los resultados siguen teniendo errores. Mostraré cinco videos elegidos al azar entre los archivos completos disponibles en mi computadora.',old=0)
s('Transferencia y fine-tuning parcial',18,'DINO propone cajas y queda congelado. SAM genera y propaga máscaras; se adaptó parcialmente su decoder, no su memoria de video. CLIP mantiene sus encoders fijos y aprende un adaptador residual. Por eso los tres componentes no se entrenan de la misma manera.',old=1)
s('Datos y categorías reservadas',16,'El catálogo tiene cien categorías: noventa para adaptación y diez reservadas. Se utilizaron trece mil trescientas noventa y cuatro muestras de train. Las categorías reservadas no aportaron recortes etiquetados a la actualización, aunque podrían ser conocidas por los modelos preentrenados.',old=2)
s('Protocolo experimental',14,'Se verificó un piloto, se adaptaron los modelos y se seleccionó la configuración en dev. Después se congeló para evaluar cuatrocientos diecinueve videos de hold-out. Las cifras que muestro provienen de resultados guardados, sin repetir entrenamiento ni evaluación.',old=3)
s('SAM: robustez al jitter sintético',18,'En las mismas muestras dev, la IoU con cajas reales prácticamente no cambia. Con cajas perturbadas pasa de setenta y siete coma setenta y seis a ochenta y siete coma cincuenta y uno por ciento. La mejora corresponde al jitter sintético usado en el experimento; no demuestra por sí sola una mejora con cualquier caja de DINO.',old=6)
s('CLIP: adaptación de las representaciones',18,'Con el encoder congelado, el adaptador aumenta el macro F uno del caché dev de cuarenta y tres coma noventa y ocho a cincuenta y uno coma ochenta y cuatro por ciento. Se selecciona la época siete. Este resultado sobre recortes debe contrastarse con el pipeline completo.',old=7)
s('Resultados globales sobre la misma geometría',20,'Las variantes usan las mismas máscaras, trayectorias y ranking. En hold-out, CLIP adaptado obtiene quince coma ochenta y cinco por ciento de video AP: uno coma treinta y uno puntos sobre CLIP enmascarado y cero coma ochenta y uno sobre DINO. AP no significa porcentaje de fotogramas correctos.',old=8)
s('La clasificación no resuelve todo el pipeline',16,'El F uno sobre matches mejora, pero la cobertura sigue en setenta y cinco coma ocho por ciento y quedan tres mil novecientas ochenta y tres predicciones sin match. Una etiqueta mejor no recupera automáticamente objetos perdidos ni corrige la geometría o la asociación.',old=9)
s('Categorías reservadas',14,'En reservadas, CLIP adaptado alcanza veintidós coma setenta y cuatro por ciento de AP frente a veintidós coma sesenta y nueve del enmascarado. El desempeño prácticamente se conserva. El soporte es de solo cincuenta y ocho instancias, por lo que no afirmo generalización amplia.',old=10)
s('Cinco videos al azar: alcance de la muestra',12,'La semilla fija seleccionó los IDs diecisiete, veinticinco, veintisiete, treinta y seiscientos seis entre siete videos locales completos. No es una muestra de todo el hold-out. En tres archivos no se puede verificar el checkpoint desde el MP cuatro.')
s('Video 17 · taza y plato',20,'Se reconocen la taza y el plato, pero aparecen etiquetas incompatibles en otras regiones. Las máscaras coloreadas no garantizan que todas las categorías sean correctas. Este ejemplo documentado permite separar un acierto visible de los errores adicionales. La reproducción termina en una pausa para examinarlo.',vid=17,
  observed='Taza y plato reconocidos; también aparecen etiquetas ajenas a la escena.',
  interpretation='Máscara visible y categoría correcta son condiciones distintas.')
s('Video 25 · una regla llamada “plate”',20,'La escena contiene una regla, pero el video exportado muestra plate y spoon. La categoría ruler no forma parte del catálogo de cien clases. Esto ilustra el riesgo de forzar una etiqueta conocida sobre un objeto fuera del vocabulario. Es una explicación compatible con el diseño, no una causa demostrada por una ablación.',vid=25,
  observed='Una regla recibe “plate”; una región pequeña recibe “spoon”.',
  interpretation='“ruler” no está en el catálogo. El sistema no ofrece rechazo calibrado de desconocidos.')
s('Video 27 · manos y objetos pequeños',20,'Aquí se conservan regiones de la persona, pero otras zonas reciben etiquetas como fish, bowl o dustpan. Las etiquetas cambian entre fotogramas. Esto muestra que propagar una máscara no garantiza estabilidad semántica. Sin una comparación controlada no puedo atribuir el fallo exclusivamente al entrenamiento de CLIP.',vid=27,
  observed='Se ven etiquetas “fish”, “bowl” y “dustpan” en regiones incompatibles.',
  interpretation='La continuidad de máscara no garantiza estabilidad de clase. La causa exacta no está aislada.')
s('Video 30 · pulpo y predicciones superpuestas',20,'El pulpo llega a recibir la etiqueta octopus, pero convive con fig, salmon y numerosas cajas superpuestas. Hay un acierto parcial dentro de una salida con errores adicionales. Este tipo de resultado explica por qué una demo puede mostrar máscaras claras y, al mismo tiempo, el sistema tener un AP global bajo.',vid=30,
  observed='Aparece “octopus”, junto con “fig” y “salmon” y varias cajas superpuestas.',
  interpretation='Un acierto no elimina predicciones adicionales ni errores de categoría o asociación.')
s('Video 606 · de cajas a máscaras y etiquetas',20,'Este ejemplo documentado de dev muestra la entrada, las cajas de DINO y la salida adaptada. DINO confunde algunas regiones de la fruta con animales; CLIP recupera papaya en varias trayectorias. Sin embargo, persisten múltiples IDs sobre regiones parecidas. La adaptación ayuda a clasificar, pero no resuelve todas las instancias.',vid=606,
  observed='CLIP recupera “papaya” en varias regiones; permanecen varios IDs sobre la fruta.',
  interpretation='La comparación visual ilustra cambios de clase; no demuestra una mejora universal.')
s('Por qué el AP sigue siendo bajo',20,'El diagnóstico de dev distingue cuatrocientos ochenta matches con clase correcta, doscientos quince incorrectos y ciento setenta y cinco objetos anotados sin match. Se añaden cuatro mil noventa y tres predicciones sin match. Hay problemas en varias etapas; la evidencia no demuestra una única causa dominante ni que todos los extras sean objetos inexistentes.',old=13)
s('Qué conclusiones permiten las métricas',16,'CLIP adaptado lidera AP macro, pero DINO gana al ponderar el AP de cada categoría por su soporte. Por eso la conclusión depende del resumen elegido. Hay una semilla, sin intervalos de AP global; cinco ejemplos locales sirven para explicar, no para reemplazar la evaluación completa.',old=14)
s('Conclusión',8,'La adaptación aporta mejoras medidas, pero persisten errores de detección, asociación y clasificación. Antes del mapa semántico se necesita una validación independiente.',old=15)
assert len(scenes)==18 and sum(x['seconds'] for x in scenes)==300
ns['scenes']=[{'title':''} for _ in range(16)]
for sc in scenes:
    if sc['old'] is not None:ns['scenes'][sc['old']]={'title':sc['title']}

def page_number(im,index):
    d=ImageDraw.Draw(im);d.rectangle((1700,1003,1919,1070),fill=BG)
    text(im,f'{index+1:02d} / 18',1740,1021,23,GRAY)
    return im

def render(index,sc):
    if sc['old'] is not None:return page_number(ns['render'](sc['old']),index)
    im=base(index,sc['title'])
    if sc['vid'] is None:
        ns['bullets'](im,[('Población local','7 IDs con videos completos. Muestreo sin reemplazo; semilla 20261213.'),
                         ('IDs seleccionados','17 · 25 · 27 · 30 · 606. El archivo 117 duplica al 17 y no cuenta como otro video.'),
                         ('Alcance','Muestra cualitativa local, no una estimación de precisión. En 25, 27 y 30 el checkpoint no es verificable.')],size=39,gap=38)
        ns['note'](im,'Sin reemplazos tras ver la calidad. No se calculó AP por clip ni se cambiaron predicciones.')
    else:
        vid=sc['vid']
        if vid in (17,606):
            text(im,sc['observed'],80,185,29,GRAY,maxw=1750)
            ns['note'](im,'Revisión guardada con etiquetas finales · Reproducción a 5 FPS y pausa · Sin nueva inferencia')
        else:
            text(im,'Exportación local original · El MP4 no permite verificar checkpoint o configuración',80,185,28,GRAY,maxw=1750)
            text(im,'Qué se observa',1280,260,36,TEAL,True)
            y=text(im,sc['observed'],1280,320,34,INK,maxw=550)
            text(im,'Qué permite interpretar',1280,y+55,34,TEAL,True)
            text(im,sc['interpretation'],1280,y+110,32,INK,maxw=550)
            ns['note'](im,'Observación cualitativa; sin anotaciones GT visibles ni métrica individual inferida.')
    return im

frames=[render(i,sc) for i,sc in enumerate(scenes)]
clip_frames={}
for vid,p in source_files.items():
    if vid not in ids:continue
    c=cv2.VideoCapture(str(p));expected=int(c.get(7));v=[]
    while True:
        ok,f=c.read()
        if not ok:break
        v.append(Image.fromarray(cv2.cvtColor(f,cv2.COLOR_BGR2RGB)))
    c.release();assert len(v)==expected
    clip_frames[vid]=v

def compose(i,sec):
    sc=scenes[i];im=frames[i].copy();vid=sc['vid']
    if vid is not None:
        frames_=clip_frames[vid]
        # Show all source frames once at their original cadence, then pause at a pre-fixed midpoint.
        idx=min(sec*5,len(frames_)-1) if sec<len(frames_)/5 else len(frames_)//2
        if vid in (17,606):
            f=ImageOps.contain(frames_[idx],(1824,684),Image.Resampling.LANCZOS);im.paste(f,(48,230))
        else:
            f=ImageOps.contain(frames_[idx],(1152,648),Image.Resampling.LANCZOS);im.paste(f,(80,245))
        phase='Reproducción original' if sec<len(frames_)/5 else f'Pausa · frame {idx+1}/{len(frames_)}'
        text(im,phase,1320,45,24,TEAL,True)
    return im

contact=Image.new('RGB',(1920,1350),'white')
for i,sc in enumerate(scenes):
    im=compose(i,sc['seconds']//2);im.save(BUILD/f'scene_{i+1:02d}.jpg')
    contact.paste(im.resize((480,270)),((i%4)*480,(i//4)*270))
contact.save(BUILD/'contact.jpg')
def tc(sec):return f'{sec//60:02d}:{sec%60:02d}'
elapsed=0;script=['# Guion · cinco videos locales y resultados medidos','',
    'Duración: 5:00. Sin audio. Ensaya y resume según tu ritmo. Los cinco videos se reproducen una vez a 5 FPS y luego quedan en pausa.','']
for sc in scenes:
    sc['start_seconds']=elapsed
    script += [f"## {tc(elapsed)}–{tc(elapsed+sc['seconds'])} · {sc['title']}",'',sc['narration'],'']
    elapsed+=sc['seconds']
script += ['## Alcance','',protocol['scope_limit'],protocol['checkpoint_limit'],
           'No se cambiaron métricas ni modelos. Los casos son observaciones visuales; no se estimó precisión con cinco clips.',
           'Medios LV-VIS: Haochen Wang y colaboradores, https://github.com/haochenheheda/LVVIS. Transformaciones: overlay ya exportado, escalado y pausas. CC BY-NC-SA 4.0; ver THIRD_PARTY_NOTICES.md.',
           'Si la rúbrica exige grabación directa de pantalla del notebook, esta presentación no sustituye ese entregable.']
(OUT/'guion_cinco_videos.md').write_text('\n'.join(script))
(OUT/'escenas.json').write_text(json.dumps(scenes,indent=2,ensure_ascii=False))
print('PREVIEWS_READY',len(scenes),elapsed,flush=True)

if __name__=='__main__':
    import sys
    if '--preview' in sys.argv:raise SystemExit(0)
    output=OUT/'resultados_y_cinco_videos_sin_voz.mp4'
    w=cv2.VideoWriter(str(output),cv2.VideoWriter_fourcc(*'avc1'),FPS,(W,H));assert w.isOpened()
    elapsed=0
    for i,sc in enumerate(scenes):
        for sec in range(sc['seconds']):
            im=compose(i,sec);d=ImageDraw.Draw(im)
            d.rectangle((0,1072,int(W*(elapsed+sec)/300),1080),fill=TEAL)
            if sc['vid'] is not None and sec<len(clip_frames[sc['vid']])/5:
                # Preserve the original five-FPS footage, rather than sampling it at one FPS.
                for k in range(5):
                    v=im.copy();idx=sec*5+k
                    if idx>=len(clip_frames[sc['vid']]):idx=len(clip_frames[sc['vid']])-1
                    f=clip_frames[sc['vid']][idx]
                    if sc['vid'] in (17,606):v.paste(ImageOps.contain(f,(1824,684),Image.Resampling.LANCZOS),(48,230))
                    else:v.paste(ImageOps.contain(f,(1152,648),Image.Resampling.LANCZOS),(80,245))
                    arr=cv2.cvtColor(np.asarray(v),cv2.COLOR_RGB2BGR)
                    for _ in range(3):w.write(arr)
            else:
                arr=cv2.cvtColor(np.asarray(im),cv2.COLOR_RGB2BGR)
                for _ in range(FPS):w.write(arr)
        elapsed+=sc['seconds'];print('SCENE',i+1,sc['title'],flush=True)
    w.release()
    c=cv2.VideoCapture(str(output));assert int(c.get(7))==4500 and int(c.get(5))==FPS;c.release()
    protocol['output']={'path':output.name,'sha256':sha(output),'seconds':300,'bytes':output.stat().st_size,'audio':False}
    (OUT/'seleccion_aleatoria.json').write_text(json.dumps(protocol,indent=2,ensure_ascii=False))
    print('VIDEO_COMPLETE',output,output.stat().st_size,flush=True)
