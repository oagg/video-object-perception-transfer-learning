"""Silent presentation of eight curated cases, using saved masks and final labels.

CPU rendering only. Does not import models, change predictions, or call evaluators.
"""
from pathlib import Path
import ast
import csv
import hashlib
import json
import sys
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageOps

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'academic/video/ocho_ejemplos_relevantes'
OUT.mkdir(parents=True, exist_ok=True)
BUILD = Path('/tmp/cv_eight_relevant_build')
BUILD.mkdir(exist_ok=True)
W, H, FPS = 1920, 1080, 15
VARIANTS = ['dino', 'clip_masked', 'clip_adapted']
source = (ROOT / 'scripts/build_results_video.py').read_text()
ns = {'__file__': str(ROOT / 'scripts/build_results_video.py')}
helpers = source.split('\nS=json.loads', 1)[0].replace("f'{i+1:02d} / 16'", "f'{i+1:02d} / 18'")
exec(compile(helpers, 'existing_design_helpers', 'exec'), ns)
node = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == 'render')
exec(compile(ast.Module(body=[node], type_ignores=[]), 'existing_slide_layouts', 'exec'), ns)
base, text, font, note = [ns[k] for k in ['base', 'text', 'font', 'note']]
BG, NAVY, INK, TEAL, GRAY, GOLD = [ns[k] for k in ['BG', 'NAVY', 'INK', 'TEAL', 'GRAY', 'GOLD']]


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def decode_rle(seg):
    """Decode saved COCO RLE in Fortran order, without a model dependency."""
    h, w = seg['size']
    encoded = seg['counts']
    if isinstance(encoded, list):
        counts = encoded
    else:
        counts = []
        pos = 0
        while pos < len(encoded):
            value, shift = 0, 0
            while True:
                char = ord(encoded[pos]) - 48
                pos += 1
                value |= (char & 31) << shift
                shift += 5
                if not char & 32:
                    if char & 16:
                        value |= -1 << shift
                    break
            if len(counts) > 2:
                value += counts[-2]
            counts.append(value)
    assert min(counts) >= 0 and sum(counts) == h * w
    arr = np.zeros(h * w, np.uint8)
    start = 0
    for index, count in enumerate(counts):
        if index % 2:
            arr[start:start + count] = 1
        start += count
    return arr.reshape((h, w), order='F')


CASES = [
    dict(split='dev', vid=50, focus=[1, 5], title='Escarabajos: una corrección clara',
         takeaway='El adaptador recupera “beetle”; las predicciones adicionales permanecen.',
         why='Corrección de clase en dos instancias del mismo tipo.',
         narration='En este video hay dos escarabajos anotados. En el ID uno, DINO termina en drone y CLIP original en mouse, mientras el adaptador recupera beetle. El segundo escarabajo ya era correcto con CLIP original. Las máscaras y los IDs son exactamente los mismos: aquí el aporte observado es semántico, no una mejora de segmentación.'),
    dict(split='dev', vid=270, focus=[6, 5], title='Tomacorriente y ventilador',
         takeaway='Un objeto pequeño mejora; el gato visible queda fuera de estas anotaciones filtradas.',
         why='Objeto cotidiano pequeño y límite del catálogo de evaluación.',
         narration='El tomacorriente, ID seis, pasa de doorknob con DINO y cellular telephone con CLIP original a wall socket con el adaptador. El ventilador ya era correcto con CLIP. También aparece un gato en la escena, pero no está entre las anotaciones de este catálogo preparado. Por eso una predicción sin match no prueba por sí sola que el objeto no exista.'),
    dict(split='dev', vid=481, focus=[2], title='Pulpo: recuperar la categoría',
         takeaway='La clase mejora de “ferret” / “fish” a “octopus”; no cambian las máscaras.',
         why='Corrección en un animal con geometría temporal ya emparejada.',
         narration='La trayectoria dos está emparejada con un pulpo anotado. DINO asigna ferret, CLIP original fish y el adaptador octopus. La IoU temporal guardada es aproximadamente cero coma noventa. Esta comparación permite ver un caso favorable de adaptación con la geometría controlada. Las demás regiones predichas se mantienen visibles para no ocultar errores adicionales.'),
    dict(split='dev', vid=606, focus=[10, 7], title='Papaya: mejora parcial y error persistente',
         takeaway='CLIP reconoce la fruta, pero el cuchillo sigue como “pencil”.',
         why='Un acierto compartido por CLIP y un fallo que el adaptador no corrige.',
         narration='La papaya muestra una limitación de atribuir todas las mejoras al adaptador. DINO termina en hippopotamus, pero CLIP original ya recupera papaya y el adaptador la conserva. En cambio, el cuchillo emparejado del ID siete queda como pencil en ambas versiones de CLIP. Varias máscaras sobre la fruta siguen presentes. Mejorar una etiqueta no resuelve todas las trayectorias.'),
    dict(split='dev', vid=382, focus=[2, 7], title='Cocina: una mejora y una regresión',
         takeaway='Recupera “person”, pero cambia “cabinet” por “refrigerator”.',
         why='Ganancia y regresión dentro de una misma escena compleja.',
         narration='Esta cocina resume por qué el resultado es mixto. Para la persona, CLIP original dice glove y el adaptador corrige person. Para el mueble del ID siete, DINO y CLIP original dicen cabinet, pero el adaptador cambia a refrigerator. La adaptación ayuda en una trayectoria y perjudica otra dentro del mismo video. No basta mostrar solo su mejor objeto.'),
    dict(split='dev', vid=437, focus=[1], title='Hipopótamo: cuando adaptar empeora',
         takeaway='CLIP original acierta; el adaptador cambia “hippopotamus” por “walrus”.',
         why='Regresión semántica con solapamiento temporal alto.',
         narration='La máscara del hipopótamo tiene una IoU temporal cercana a cero coma noventa y siete en el match registrado. CLIP original clasifica hippopotamus correctamente, pero el adaptador la transforma en walrus. Aquí una máscara buena convive con una etiqueta mala. Es una regresión real; este caso aislado no demuestra sobreajuste ni identifica por sí solo su causa.'),
    dict(split='holdout', vid=799, focus=[2], title='Koala: categoría reservada',
         takeaway='CLIP ya acierta en la reservada “koala”; el adaptador conserva ese acierto.',
         why='Conservación de una categoría fuera de la adaptación etiquetada.',
         narration='Koala es una de las diez categorías reservadas fuera de la adaptación etiquetada. DINO termina en ferret, mientras CLIP original y adaptado mantienen koala. El ejemplo ilustra conservación de conocimiento, no un concepto necesariamente nuevo: los modelos preentrenados podrían conocerlo. Este video es hold-out ya evaluado; se reutiliza únicamente para explicar el resultado congelado.'),
    dict(split='holdout', vid=529, focus=[9, 2], title='Automóvil: acierto y límite en hold-out',
         takeaway='Recupera “car”, pero la persona sigue como “hat”; persisten regiones extra.',
         why='Categoría reservada útil para un futuro mapa semántico y fallo simultáneo.',
         narration='El automóvil también es una categoría reservada. En el ID nueve, DINO termina en lawn mower y CLIP original en license plate; el adaptador recupera car. Sin embargo, la persona del ID dos sigue clasificada como hat. Las predicciones adicionales se conservan. El caso muestra una mejora concreta útil para un mapa semántico y, al mismo tiempo, por qué todavía no afirmamos fiabilidad para un robot.'),
]

provenance = {'selection': 'curated explanatory cases, not random or representative',
              'selection_unit': 'split + video ID', 'cases': [], 'source_sha256': {},
              'models_executed': False, 'new_training': False, 'new_inference': False,
              'new_evaluation': False, 'prediction_filtering': False,
              'rendering': 'original JPEGs; all saved masks; final trajectory labels from saved evidence',
              'focus': 'Two or fewer matched tracks highlighted in a table; all other masks and IDs remain visible.',
              'media_license': 'LV-VIS, Wang et al., CC BY-NC-SA 4.0; see THIRD_PARTY_NOTICES.md'}
sources = [ROOT / 'results/observed/final_summary.json', ROOT / 'results/observed/weighted_ap.json',
           ROOT / 'results/observed/summary.json', ROOT / 'academic/video/ocho_ejemplos_relevantes/fuentes/MANIFEST.json']
datasets, metrics = {}, {}
for split in ['dev', 'holdout']:
    ds_path = ROOT / f'data/prepared_100_v1/{split}.json'
    run = ROOT / 'runs/exp100_v1' / ('dev_compare_sam_clip' if split == 'dev' else 'final_holdout')
    datasets[split] = read(ds_path)
    metrics[split] = read(run / 'metrics.json')
    sources += [ds_path, run / 'metrics.json']
categories = datasets['dev']['categories']
names = {c['id']: c['name'] for c in categories}
ids = [c['id'] for c in categories]


def label(name):
    return name.replace('_(computer_equipment)', '').replace('_(automobile)', '').replace('_(animal)', '').replace('_', ' ')


for case in CASES:
    split, vid = case['split'], case['vid']
    run = ROOT / 'runs/exp100_v1' / ('dev_compare_sam_clip' if split == 'dev' else 'final_holdout')
    track_path = run / f'tracks_{vid}.json'
    tracks = read(track_path)
    final = {}
    for tr in tracks:
        tid = tr['track_id']
        final[tid] = {}
        for variant in VARIANTS:
            values = tr['evidence'].get(variant) or tr['evidence']['dino']
            cid = ids[int(np.asarray(values).mean(axis=0).argmax())]
            final[tid][variant] = cid
    pairs = {variant: {(p['video_id'], p['predicted_track_id']): p for p in metrics[split]['variants'][variant]['classification']['matched_pairs']} for variant in VARIANTS}
    rows = []
    for tid in case['focus']:
        p = pairs['clip_adapted'][vid, tid]
        for variant in VARIANTS:
            assert pairs[variant][vid, tid]['predicted_category_id'] == final[tid][variant]
        rows.append({'track_id': tid, 'annotation_id': p['annotation_id'],
                     'gt': names[p['actual_category_id']], 'temporal_iou': p['temporal_iou'],
                     **{variant: names[final[tid][variant]] for variant in VARIANTS}})
    frames = [Image.open(p).convert('RGB') for p in sorted((OUT / f'fuentes/{split}/{vid}').glob('*.jpg'))]
    v = next(v for v in datasets[split]['videos'] if v['id'] == vid)
    assert len(frames) == v['length']
    case.update(rows=rows, tracks=tracks, final=final, frames=frames)
    sources.append(track_path)
    provenance['cases'].append({k: v for k, v in case.items() if k not in ['tracks', 'final', 'frames']})
    provenance['cases'][-1]['all_track_labels'] = {str(tid): {k: names[cid] for k, cid in values.items()} for tid, values in final.items()}
    print('CASE_READY', split, vid, 'frames', len(frames), 'tracks', len(tracks), flush=True)

for p in sources:
    provenance['source_sha256'][str(p.relative_to(ROOT))] = sha(p)

scenes = []


def scene(title, seconds, narration, old=None, case=None):
    scenes.append(dict(title=title, seconds=seconds, narration=narration, old=old, case=case))


scene('Qué mejora y qué sigue fallando', 10, 'Este video explica resultados reales del proyecto. Veremos ocho casos elegidos por su valor explicativo: correcciones, aciertos conservados y regresiones. No son una muestra representativa ni una nueva evaluación.', old=0)
scene('Transferencia y fine-tuning parcial', 20, 'DINO propone cajas y queda congelado. SAM segmenta y propaga; se adapta parcialmente su decoder, sin entrenar su memoria de video. CLIP conserva sus encoders y aprende un adaptador residual. Así aprovechamos conocimiento preentrenado con una actualización pequeña. Las comparaciones visuales posteriores mantendrán exactamente las mismas máscaras e identificadores.', old=1)
scene('Datos y categorías reservadas', 18, 'El catálogo tiene cien categorías: noventa para adaptación y diez reservadas. Se usaron trece mil trescientas noventa y cuatro muestras train, procedentes de mil ochocientos cuarenta videos seleccionados. Las reservadas no entraron en las actualizaciones etiquetadas; podrían ser conocidas por el preentrenamiento.', old=2)
scene('Cómo se obtuvieron los resultados', 16, 'Se verificó el pipeline, se adaptó y seleccionó en dev, y se congeló antes del hold-out. Ahora reutilizamos archivos existentes de cuatrocientos dieciocho videos dev y cuatrocientos diecinueve de hold-out. No estamos ejecutando modelos en vivo.', old=3)
scene('SAM: robustez al jitter sintético', 18, 'En las mismas muestras dev, la IoU con cajas reales casi no cambia. Con cajas perturbadas pasa de setenta y siete coma setenta y seis a ochenta y siete coma cincuenta y uno por ciento. Esto demuestra robustez en esa condición sintética; no aísla la ganancia con todas las cajas reales de DINO.', old=6)
scene('CLIP: adaptación del espacio visual', 18, 'En el caché dev, el adaptador aumenta el macro F uno de cuarenta y tres coma noventa y ocho a cincuenta y uno coma ochenta y cuatro por ciento. Se selecciona la época siete. Es una medición sobre recortes; debemos contrastarla con el pipeline completo.', old=7)
scene('Comparación global controlada', 22, 'Las variantes usan las mismas máscaras, IDs y ranking. En hold-out, CLIP adaptado alcanza quince coma ochenta y cinco por ciento de video AP, frente a catorce coma cincuenta y cuatro del CLIP enmascarado y quince coma cero cuatro de DINO. Hay mejora macro, pero es moderada y no beneficia a todos los objetos.', old=8)
scene('Cómo leer los ocho ejemplos', 16, 'Primero veremos la entrada original. Después aparecerán tres paneles con idénticas máscaras de SAM y etiquetas finales guardadas de cada clasificador. Los IDs permiten seguir los mismos objetos. La tabla destaca uno o dos matches ya registrados; todas las demás máscaras permanecen visibles. No son cajas originales de DINO ni predicciones nuevas.')
for i, case in enumerate(CASES):
    scene(case['title'], 28, case['narration'], case=i)
scene('Qué explican estos casos', 18, 'La adaptación puede corregir una etiqueta, conservar otra o perjudicarla. En hold-out la cobertura permanece en setenta y cinco coma ocho por ciento y hay tres mil novecientas ochenta y tres predicciones sin match. Sin match no siempre significa objeto inexistente. Una buena máscara no garantiza una buena clase ni una asociación correcta.', old=9)
scene('Conclusión: aporte medido, límites visibles', 10, 'CLIP adaptado mejora el AP macro, pero DINO gana el resumen ponderado por soporte. Estos ocho ejemplos explican resultados, no prueban superioridad universal. Antes del mapa semántico hace falta validación independiente.')
assert len(scenes) == 18 and sum(x['seconds'] for x in scenes) == 390
ns['scenes'] = [{'title': ''} for _ in range(16)]
for sc in scenes:
    if sc['old'] is not None:
        ns['scenes'][sc['old']] = {'title': sc['title']}


def page(im, i):
    ImageDraw.Draw(im).rectangle((1700, 1003, 1919, 1070), fill=BG)
    text(im, f'{i+1:02d} / 18', 1740, 1021, 23, GRAY)
    return im


def render_static(i):
    sc = scenes[i]
    if sc['old'] is not None:
        im = page(ns['render'](sc['old']), i)
        if i == 0:
            ImageDraw.Draw(im).rectangle((80, 270, 1860, 880), fill=BG)
            text(im, 'Ocho videos.\nAciertos y errores reales.', 100, 290, 82, NAVY, True)
            text(im, 'DINO → SAM 2.1 → CLIP con adaptador residual', 105, 550, 43, TEAL, True)
            text(im, 'Animales · objetos cotidianos · escenas complejas', 105, 640, 39, GRAY)
            text(im, '6 casos dev + 2 hold-out · Selección explicativa', 105, 740, 39, INK, True)
        return im
    im = base(i, sc['title'])
    if sc['case'] is not None:
        c = CASES[sc['case']]
        text(im, f"CASO {sc['case']+1:02d} / 08  ·  {c['split'].upper()}  ·  VIDEO {c['vid']}", 82, 183, 27, TEAL, True)
    elif i == 7:
        ns['bullets'](im, [('01  Entrada original', 'Se reproduce el video sin predicciones.'),
                          ('02  Comparación controlada', 'Las mismas máscaras e IDs de SAM; cambian únicamente las etiquetas finales.'),
                          ('03  Evidencia por trayectoria', 'Tabla de matches guardados: clase anotada, etiquetas e IoU temporal.')], size=40, gap=36)
        note(im, 'Selección intencional para explicación; no aleatoria ni representativa. Sin nueva evaluación.')
    else:
        ns['bullets'](im, [('Aporte medido', 'CLIP adaptado mejora el AP macro; SAM mejora bajo jitter sintético.'),
                          ('El límite importa', 'Hay regresiones y predicciones adicionales. DINO gana el AP ponderado por soporte.'),
                          ('Siguiente paso', 'Validar en un protocolo independiente antes del mapa semántico.')], size=39, gap=35)
        note(im, 'Evidencia existente · Sin voz · Sin reentrenar ni repetir hold-out')
    return im


static = [render_static(i) for i in range(len(scenes))]
panel_cache = {}


def panels(case, t):
    key = case['split'], case['vid'], t
    if key in panel_cache:
        return panel_cache[key]
    original = np.asarray(case['frames'][t])
    arr = original.copy()
    annotations = []
    for tr in case['tracks']:
        seg = tr['segmentations'][t]
        if not seg:
            continue
        mask = decode_rle(seg).astype(bool)
        assert mask.shape == original.shape[:2]
        if not mask.any():
            continue
        tid = tr['track_id']
        color = np.random.default_rng(tid).integers(60, 240, 3)
        arr[mask] = (0.7 * arr[mask] + 0.3 * color).astype(np.uint8)
        yy, xx = np.where(mask)
        annotations.append((tid, int(xx.min()), int(yy.min()), int(xx.max()), int(yy.max())))
    for tid, x1, y1, x2, y2 in annotations:
        color = (255, 204, 66) if tid in case['focus'] else (230, 235, 241)
        cv2.rectangle(arr, (x1, y1), (x2, y2), color, 3 if tid in case['focus'] else 1)
        y = max(23, y1 + 23)
        cv2.putText(arr, str(tid), (x1 + 3, y), cv2.FONT_HERSHEY_SIMPLEX, .7, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(arr, str(tid), (x1 + 3, y), cv2.FONT_HERSHEY_SIMPLEX, .7, color, 2, cv2.LINE_AA)
    # Geometry is rendered once and copied verbatim across all three panels.
    im = ImageOps.contain(Image.fromarray(arr), (590, 365), Image.Resampling.LANCZOS)
    panel_cache[key] = im
    return im


def compose(i, sec):
    sc = scenes[i]
    im = static[i].copy()
    if sc['case'] is None:
        return im
    c = CASES[sc['case']]
    n = len(c['frames'])
    if sec < 6:
        t = min(int(sec * 5), n - 1)
        f = ImageOps.contain(c['frames'][t], (1600, 650), Image.Resampling.LANCZOS)
        im.paste(f, ((W - f.width)//2, 245 + (650-f.height)//2))
        text(im, 'Entrada original · sin predicciones', 1030, 183, 28, GRAY)
        note(im, 'A continuación: mismas máscaras de SAM e IDs, tres clasificadores.')
        return im
    elapsed = sec - 6
    playing = elapsed < n / 5
    t = min(int(elapsed * 5), n-1) if playing else n // 2
    text(im, ('Reproducción a 5 FPS' if playing else f'Pausa · frame {t+1}/{n}'), 1400, 183, 26, GRAY)
    titles = ['DINO + SAM', 'CLIP original + SAM', 'CLIP adaptado + SAM']
    f = panels(c, t)
    for k, x in enumerate([55, 665, 1275]):
        text(im, titles[k], x, 238, 33, TEAL if k == 2 else NAVY, True)
        im.paste(f, (x + (590-f.width)//2, 290 + (365-f.height)//2))
    text(im, 'Etiquetas finales del mismo ID', 65, 678, 30, NAVY, True)
    text(im, 'Clase anotada e IoU temporal del match guardado', 1000, 680, 26, GRAY)
    y = 731
    for row in c['rows']:
        tid = row['track_id']
        text(im, f"ID {tid} · GT: {label(row['gt'])} · tIoU {row['temporal_iou']:.3f}", 65, y, 27, INK, True)
        y += 38
        for k, variant in enumerate(VARIANTS):
            value = label(row[variant])
            color = TEAL if row[variant] == row['gt'] else '#A34E38'
            text(im, value, [65, 675, 1285][k], y, 30, color, True, maxw=570)
        y += 54
    text(im, c['takeaway'], 82, 930, 28, NAVY, True, maxw=1740)
    text(im, 'Todas las máscaras visibles · Tabla: IDs destacados · Geometría idéntica, etiquetas finales distintas', 82, 975, 22, GRAY)
    return im


elapsed = 0
script = ['# Guion · ocho ejemplos relevantes', '',
          'Duración: 6:30. Sin voz ni música. Primero entrada original; después comparación a 5 FPS y pausa. Las etiquetas comparadas son finales de trayectoria, no etiquetas provisionales del MP4 original.', '',
          'Selección intencional para explicar aciertos, límites y regresiones. No representa la distribución de todo el conjunto. No se ajustó ningún modelo ni umbral a partir de estos ejemplos.', '']
for i, sc in enumerate(scenes):
    sc['start_seconds'] = elapsed
    end = elapsed + sc['seconds']
    tc = lambda x: f'{x//60:02d}:{x%60:02d}'
    script += [f"## {tc(elapsed)}–{tc(end)} · {sc['title']}", '', sc['narration'], '']
    if sc['case'] is not None:
        c = CASES[sc['case']]
        script += [f"Fuente: {c['split']}, video {c['vid']}. Motivo: {c['why']}", '',
                   '| ID | Clase anotada | DINO | CLIP original | Adaptado | tIoU |',
                   '| --- | --- | --- | --- | --- | --- |']
        for r in c['rows']:
            script += [f"| {r['track_id']} | {r['gt']} | {r['dino']} | {r['clip_masked']} | {r['clip_adapted']} | {r['temporal_iou']:.3f} |"]
        script += ['', 'El match y su IoU provienen del evaluador ya ejecutado. No se estimó AP con este caso.', '']
    elapsed = end
script += ['## Atribución y alcance', '',
           'Medios LV-VIS: Wang et al., https://github.com/haochenheheda/LVVIS. Derivado con máscaras, identificadores, tablas, escalado y pausas. CC BY-NC-SA 4.0; consultar THIRD_PARTY_NOTICES.md.',
           'La presentación reutiliza predicciones guardadas. No sustituye una grabación de pantalla del notebook si la rúbrica la exige.',
           'No se muestran GT como máscaras: la referencia anotada aparece únicamente en la tabla del match existente. Los paneles DINO + SAM muestran etiquetas DINO sobre máscaras SAM, no segmentación producida por DINO.']
(OUT / 'guion_narracion.md').write_text('\n'.join(script))
(OUT / 'seleccion_y_evidencia.json').write_text(json.dumps(provenance, indent=2, ensure_ascii=False))
(OUT / 'escenas.json').write_text(json.dumps(scenes, indent=2, ensure_ascii=False))
with (OUT / 'comparacion_trayectorias.csv').open('w') as f:
    writer = csv.DictWriter(f, fieldnames=['split','video_id','track_id','annotation_id','gt','dino','clip_masked','clip_adapted','temporal_iou'])
    writer.writeheader()
    for c in CASES:
        for row in c['rows']:
            writer.writerow(dict(split=c['split'], video_id=c['vid'], **row))

contact = Image.new('RGB', (1920, 1350), 'white')
for i, sc in enumerate(scenes):
    im = compose(i, sc['seconds']/2)
    im.save(BUILD / f'scene_{i+1:02d}.jpg')
    contact.paste(im.resize((480,270)), ((i%4)*480,(i//4)*270))
contact.save(BUILD/'contact.jpg', quality=94)
print('PREVIEWS_READY', len(scenes), elapsed, flush=True)

if __name__ == '__main__' and '--preview' not in sys.argv:
    output = OUT/'presentacion_ocho_ejemplos_sin_voz.mp4'
    writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*'avc1'), FPS, (W,H))
    assert writer.isOpened()
    try:
        for i, sc in enumerate(scenes):
            # Source videos are sampled at 5 FPS; repeat each source frame three times.
            for tick in range(sc['seconds']*5):
                im = compose(i, tick/5)
                d = ImageDraw.Draw(im)
                d.rectangle((0,1072,int(W*(sc['start_seconds']+tick/5)/390),1079), fill=TEAL)
                frame = cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR)
                for _ in range(3):
                    writer.write(frame)
            print('SCENE_RENDERED', i+1, sc['title'], flush=True)
    finally:
        writer.release()
    cap = cv2.VideoCapture(str(output))
    count, rate = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    assert count == 5850 and rate == FPS
    print('VIDEO_COMPLETE', output, output.stat().st_size, flush=True)
