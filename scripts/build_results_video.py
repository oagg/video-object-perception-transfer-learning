"""Create a silent evidence-based presentation video; never imports CV models."""
from pathlib import Path
import hashlib
import json
import textwrap
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'academic/video'
BUILD = Path('/tmp/cv_demo_build')
OUT.mkdir(parents=True, exist_ok=True)
BUILD.mkdir(parents=True, exist_ok=True)
W, H, FPS = 1920, 1080, 15
BG, NAVY, INK, TEAL, GRAY, GOLD = '#F7F8FA', '#172D4E', '#1D2D42', '#178879', '#526174', '#D6AD51'
FONT = Path('/System/Library/Fonts/Supplemental')
def font(n, bold=False):
    return ImageFont.truetype(str(FONT / ('Arial Bold.ttf' if bold else 'Arial.ttf')), n)
def text(im, s, x, y, size=38, color=INK, bold=False, maxw=None, leading=1.28):
    d=ImageDraw.Draw(im); f=font(size,bold)
    lines=[]
    for paragraph in s.split('\n'):
        line=''
        for word in paragraph.split():
            candidate=(line+' '+word).strip()
            if maxw and d.textlength(candidate,font=f)>maxw and line:
                lines.append(line);line=word
            else:line=candidate
        lines.append(line)
    for line in lines:
        d.text((x,y),line,font=f,fill=color);y+=int(size*leading)
    return y
def base(i,title,sub=''):
    im=Image.new('RGB',(W,H),BG);d=ImageDraw.Draw(im)
    d.rectangle((0,0,W,15),fill=GOLD)
    text(im,'VIDEO OBJECT PERCEPTION  /  USFQ',80,42,24,NAVY,True)
    text(im,title,80,101,54,NAVY,True,maxw=1770)
    if sub:text(im,sub,82,180,29,GRAY,maxw=1750)
    d.line((80,1000,1840,1000),fill='#CCD3DC',width=2)
    text(im,'Omar Andrés Gordillo  ·  Medios LV-VIS: Wang et al.  ·  CC BY-NC-SA 4.0',80,1021,23,GRAY)
    text(im,f'{i+1:02d} / 16',1740,1021,23,GRAY)
    return im
def note(im,s):text(im,s,85,925,31,NAVY,True,maxw=1740)
def bullets(im,items,x=100,y=270,width=1700,size=40,gap=38):
    for label,body in items:
        y=text(im,label,x,y,size,TEAL,True,maxw=width)
        y=text(im,body,x,y+8,size-4,INK,maxw=width)+gap
    return y
def asset(im,name,box):
    p=ROOT/'docs/assets'/name
    a=Image.open(p).convert('RGB')
    # Remove only the surrounding whitespace; never remove chart content.
    a=ImageOps.contain(a,(box[2]-box[0],box[3]-box[1]),Image.Resampling.LANCZOS)
    im.paste(a,(box[0]+((box[2]-box[0])-a.width)//2,box[1]+((box[3]-box[1])-a.height)//2))
def table(im,headers,rows,x=95,y=285,widths=None,rowh=95,size=36):
    d=ImageDraw.Draw(im); widths=widths or [1700/len(headers)]*len(headers)
    xx=x
    for h,w in zip(headers,widths):text(im,h,int(xx),y,size-4,NAVY,True);xx+=w
    y+=65;d.line((x,y,x+sum(widths),y),fill=TEAL,width=4)
    for row in rows:
        xx=x;y+=24
        for val,w in zip(row,widths):text(im,str(val),int(xx),y,size,INK,maxw=int(w)-25);xx+=w
        y+=rowh-24;d.line((x,y,x+sum(widths),y),fill='#D9DFE6',width=2)

S=json.loads((ROOT/'results/observed/summary.json').read_text())
F=json.loads((ROOT/'results/observed/final_summary.json').read_text())
weighted=json.loads((ROOT/'results/observed/weighted_ap.json').read_text())
diag=json.loads((ROOT/'results/observed/unmatched_diagnostics_v1.json').read_text())
scenes=[]
def scene(title,seconds,narration,source):
    scenes.append({'title':title,'seconds':seconds,'narration':narration,'source':source})

scene('¿Qué aporta adaptar SAM y CLIP?',12,
      'Este proyecto estudia cuánto aporta adaptar modelos preentrenados para reconocer objetos en video. Voy a mostrar cómo se obtuvieron los resultados, qué mejoras se observaron y qué errores siguen presentes.',
      'results/observed/final_summary.json')
scene('Transferencia y fine-tuning parcial',18,
      'Grounding DINO propone cajas. SAM produce máscaras y las propaga en el tiempo. CLIP asigna etiquetas a los recortes. DINO queda congelado; en SAM se adapta el decoder, y en CLIP se entrena únicamente un adaptador residual sobre el encoder congelado.',
      'docs/EXPERIMENTS.md; results/observed/summary.json')
scene('Datos y categorías reservadas',18,
      'El catálogo contiene cien categorías. Noventa participan en la adaptación y diez se reservan fuera de las muestras etiquetadas de actualización. Se seleccionaron trece mil trescientas noventa y cuatro muestras de entrenamiento. Las categorías reservadas podrían ser conocidas por el preentrenamiento.',
      'results/observed/summary.json; results/observed/reserved_support.json')
scene('Cómo se obtuvieron los resultados',16,
      'Primero se verificó el pipeline con pilotos en dev. Después se adaptaron SAM y CLIP. La configuración se seleccionó en dev, se congeló y se ejecutó sobre cuatrocientos diecinueve videos de hold-out. Este video solo lee esa evidencia existente.',
      'results/observed/final_summary.json; docs/EXPERIMENTS.md')
scene('Qué mide cada resultado',14,
      'Una máscara visualmente precisa no garantiza una buena predicción completa. Video AP combina categoría, segmentación temporal y orden de confianza. El F uno mostrado corresponde solo a trayectorias emparejadas; no incluye por sí mismo todos los objetos perdidos y predicciones extra.',
      'docs/RESULTS.md; results/observed/holdout_metrics.json')
scene('SAM: tres épocas de adaptación',16,
      'SAM se entrenó durante tres épocas con el decoder parcialmente adaptable. La pérdida de entrenamiento disminuyó y el checkpoint elegido fue el de la tercera época. Esto comprueba que el ajuste funciona, pero la mejora debe medirse por separado y sobre las mismas muestras.',
      'results/observed/summary.json; docs/assets/sam_training.png')
scene('SAM: mejora bajo perturbación sintética',18,
      'En las mismas mil trescientas veintitrés muestras dev, la IoU con cajas reales quedó prácticamente igual. Con cajas perturbadas pasó de setenta y siete coma setenta y seis a ochenta y siete coma cincuenta y uno por ciento. Es robustez al jitter sintético, no una demostración aislada con cajas reales de DINO.',
      'results/observed/summary.json; results/observed/sam_paired.json')
scene('CLIP: adaptación del espacio visual',18,
      'En CLIP se mantuvo el encoder fijo y se entrenó un adaptador residual. El macro F uno de dev sobre el caché pasó de cuarenta y tres coma noventa y ocho a cincuenta y uno coma ochenta y cuatro por ciento. Se eligió la época siete. Esta métrica de recortes no equivale al AP del pipeline.',
      'results/observed/summary.json; docs/assets/clip_training.png')
scene('Comparación global de clasificación',22,
      'Para aislar la clasificación, las cuatro variantes usan las mismas máscaras, trayectorias y ranking. En hold-out, CLIP adaptado alcanza quince coma ochenta y cinco por ciento de AP: uno coma treinta y uno puntos sobre CLIP enmascarado y cero coma ochenta y uno sobre DINO. La mejora existe, pero es moderada.',
      'results/observed/final_summary.json; docs/assets/final_ablation.png')
scene('La cobertura y los errores siguen ahí',16,
      'El F uno sobre matches mejora hasta cincuenta y cuatro coma cincuenta por ciento. Sin embargo, la cobertura permanece en setenta y cinco coma ocho por ciento y quedan tres mil novecientas ochenta y tres predicciones sin match. Cambiar etiquetas no cambia la geometría ni recupera automáticamente trayectorias ausentes.',
      'results/observed/final_summary.json')
scene('Qué ocurrió con las reservadas',14,
      'En las diez categorías reservadas, CLIP adaptado y CLIP enmascarado quedan prácticamente iguales: veintidós coma setenta y cuatro frente a veintidós coma sesenta y nueve por ciento de AP. Solo hay cincuenta y ocho instancias hold-out, por lo que la conclusión debe ser prudente.',
      'results/observed/reserved_support.json')
scene('Mismos objetos, diferentes etiquetas',20,
      'Este ejemplo de dev muestra exactamente las mismas máscaras e identificadores. DINO confunde regiones de la papaya con animales. CLIP asigna papaya a varias de ellas, pero mantiene múltiples trayectorias sobre regiones similares. Corregir una categoría no garantiza detectar y asociar correctamente cada instancia.',
      'docs/assets/comparison_four_classifiers.png; dev video 606, frame 8')
scene('Ejemplo real del hold-out: video 17',20,
      'A la izquierda está el video original; al centro, las cajas propuestas; y a la derecha, las máscaras y etiquetas finales guardadas. La taza y el plato se reconocen, pero también aparecen etiquetas incompatibles con la escena. Es una revisión offline, con reproducción y pausa para analizar el resultado.',
      'results/exploratory/dev_confidence_v1/review_original_holdout_17.mp4')
scene('Por qué el AP sigue siendo bajo',20,
      'El diagnóstico de dev separa cuatrocientos ochenta matches con clase correcta, doscientos quince con clase incorrecta y ciento setenta y cinco objetos anotados sin match. Hay además cuatro mil noventa y tres predicciones sin match. Son varios cuellos de botella: localización, asociación, clasificación y ranking; no se demostró una causa única dominante.',
      'results/observed/unmatched_diagnostics_v1.json; results/observed/final_summary.json')
scene('El resultado depende de cómo se resume',16,
      'CLIP adaptado lidera el AP macro, pero DINO gana cuando se pondera el AP de cada categoría por su número de instancias. Por eso no afirmo superioridad universal. Además, hay una sola semilla y no hay intervalos de AP global; el análisis posterior al hold-out es exploratorio.',
      'results/observed/weighted_ap.json; results/observed/ap_uncertainty_status.json')
scene('Conclusión y siguiente paso',12,
      'La adaptación aporta evidencia útil, especialmente en clasificación, pero todavía no entrega percepción fiable para un robot. El siguiente paso es validar y corregir los cuellos de botella en un nuevo protocolo independiente antes de construir un mapa semántico.',
      'docs/RESULTS.md; docs/EXPERIMENTS.md')

def render(i):
    sc=scenes[i]; im=base(i,sc['title'])
    if i==0:
        text(im,'Percepción de objetos\nen video',100,285,88,NAVY,True)
        text(im,'Grounding DINO  →  SAM 2.1  →  CLIP',105,530,46,TEAL,True)
        text(im,'Transferencia · Adaptación · Evaluación controlada',105,620,39,GRAY)
        text(im,'100 categorías   |   418 videos dev   |   419 hold-out',105,735,43,INK,True)
        note(im,'Resultados medidos y limitaciones; video preparado sin narración')
    elif i==1:
        table(im,['Componente','Se conserva fijo','Se actualiza'],[
          ['Grounding DINO','Detector completo','Sin adaptación'],
          ['SAM 2.1 Hiera Base+','Encoder, prompts y memoria','Decoder parcial: 4,19 M'],
          ['CLIP ViT-B/16','Encoder visual y textual','Adaptador: 131.712']],widths=[530,640,540],rowh=125,size=35)
        text(im,'Cajas  →  máscaras y trayectorias  →  etiquetas',100,810,46,TEAL,True)
        note(im,'SAM: ajuste por imagen; la memoria de video no se entrena')
    elif i==2:
        table(im,['Conjunto','Videos disponibles','Muestras de adaptación'],[
          ['Train','3.076','13.394'],['Dev','418','1.323'],['Hold-out','419','0']],widths=[500,610,630],rowh=110)
        text(im,'90 categorías adaptables  +  10 reservadas',100,785,46,TEAL,True)
        note(im,'Reservadas de adaptación etiquetada; exposición al preentrenamiento desconocida')
    elif i==3:
        bullets(im,[('01  Piloto en dev','Modelos reales, rutas, tiempos y memoria GPU.'),('02  Adaptación y selección en dev','SAM: época 3. CLIP: época 7. Comparaciones sobre geometría compartida.'),('03  Configuración congelada → hold-out','418 videos dev y 419 hold-out. Sin volver a ajustar tras el test.')],size=41,gap=40)
        note(im,'Esta presentación reutiliza archivos registrados; no repite modelos ni evaluación')
    elif i==4:
        bullets(im,[('IoU de máscara','Solapamiento espacial. Aquí se mide en muestras y condiciones definidas.'),('F1 sobre matches','Calidad de clasificación entre trayectorias emparejadas.'),('Video AP','Exige categoría y segmentación temporal correctas; depende del ranking.')],size=42,gap=43)
        note(im,'AP ≠ porcentaje de fotogramas correctos; un buen match no resume todo el sistema')
    elif i==5:
        asset(im,'sam_training.png',(80,245,1840,830));note(im,'Checkpoint elegido por dev: época 3 · Sin gradientes en parámetros congelados')
    elif i==6:
        asset(im,'sam_robustness.png',(110,245,1810,840));note(im,'Misma familia de jitter usada en train: no prueba mejora general con cajas de DINO')
    elif i==7:
        asset(im,'clip_training.png',(190,230,1730,850));note(im,'Macro-F1 en caché dev: 43,98 % → 51,84 % · Encoder congelado · Época 7')
    elif i==8:
        asset(im,'final_ablation.png',(65,245,1855,820));note(im,'Hold-out: +1,31 pp sobre CLIP enmascarado; +0,81 pp sobre DINO')
    elif i==9:
        table(im,['Hold-out','DINO','CLIP adaptado'],[
          ['Video AP','15,04 %','15,85 %'],['F1 sobre matches','41,52 %','54,50 %'],['Cobertura de tracks','75,8 %','75,8 %'],['Predicciones sin match','3.983','3.983']],widths=[850,420,450],rowh=110)
        note(im,'744 matches / 982 trayectorias GT · La comparación mantiene máscaras e IDs')
    elif i==10:
        text(im,'10 categorías fuera de la adaptación etiquetada',100,280,48,TEAL,True)
        table(im,['Hold-out reservado','Video AP'],[['CLIP enmascarado','22,69 %'],['CLIP adaptado','22,74 %']],x=105,y=425,widths=[1050,550],rowh=120,size=43)
        text(im,'Solo 58 instancias anotadas; diferencia de +0,05 pp',105,815,40,INK)
        note(im,'No implica conceptos nunca vistos por los modelos preentrenados')
    elif i==11:
        asset(im,'comparison_four_classifiers.png',(55,250,1865,830));note(im,'Dev · video 606, frame 8 · Mismas máscaras, IDs y ranking · Solo cambian etiquetas')
    elif i==12:
        text(im,'Entrada original  →  cajas DINO  →  SAM + CLIP adaptados',80,185,32,GRAY)
        note(im,'Revisión offline · Reproduce 4 s y pausa · Aciertos y errores se conservan')
    elif i==13:
        table(im,['Diagnóstico de dev','Trayectorias'],[['Match y clase correcta','480'],['Match y clase incorrecta','215'],['GT sin match geométrico','175'],['Predicciones sin match','4.093']],widths=[1250,460],rowh=110)
        note(im,'Sin match no equivale siempre a objeto inexistente; no se probó una causa dominante')
    elif i==14:
        table(im,['Hold-out','DINO','CLIP adaptado'],[['AP macro','15,04 %','15,85 %'],['AP de categorías ponderado','25,61 %','21,88 %']],widths=[850,420,450],rowh=125)
        text(im,'El ponderado usa soporte por categoría; no es AP agrupado.',100,705,37,GRAY)
        text(im,'Una semilla · Sin intervalos de AP global · Sin validación de despliegue',100,795,36,INK,maxw=1700)
        note(im,'Mayor AP macro no demuestra superioridad en todas las categorías')
    elif i==15:
        bullets(im,[('Aporte medido','CLIP adaptado mejora el AP macro; SAM resiste mejor el jitter sintético.'),('Límite actual','Persisten omisiones, etiquetas erróneas y trayectorias sin match.'),('Continuación','Validación independiente y diagnóstico por etapa antes del mapa semántico.')],size=41,gap=43)
        text(im,'Medios: github.com/haochenheheda/LVVIS · Recortes, máscaras y etiquetas añadidos',100,850,25,GRAY)
        text(im,'Licencia de medios derivados: creativecommons.org/licenses/by-nc-sa/4.0/',100,886,25,GRAY)
        note(im,'No se reentrenó ni se reejecutó hold-out para producir este video')
    return im

frames=[render(i) for i in range(len(scenes))]
focus=base(11,'Mismos objetos, diferentes etiquetas')
text(focus,'Detalle ampliado de DINO y CLIP adaptado, sin modificar predicciones',85,185,31,GRAY)
comparison=Image.open(ROOT/'docs/assets/comparison_four_classifiers.png').convert('RGB')
for box,label,x in [((0,175,555,683),'DINO',85),((1680,175,2238,683),'CLIP adaptado',1015)]:
    crop=ImageOps.contain(comparison.crop(box),(820,610),Image.Resampling.LANCZOS)
    text(focus,label,x,245,36,TEAL,True)
    focus.paste(crop,(x,300))
note(focus,'La etiqueta mejora en algunas regiones; varias trayectorias siguen cubriendo la papaya')
focus.save(BUILD/'comparison_focus.png')
for i,im in enumerate(frames):im.save(BUILD/f'scene_{i+1:02d}.png')
contact=Image.new('RGB',(1920,1080),'white')
for i,im in enumerate(frames):contact.paste(im.resize((480,270)),((i%4)*480,(i//4)*270))
contact.save(BUILD/'contact_sheet.jpg',quality=93)

def timecode(t):return f'{t//60:02d}:{t%60:02d}'
def srt_time(t):return f'{t//3600:02d}:{t//60%60:02d}:{t%60:02d},000'
elapsed=0; script=['# Guion para narrar la presentación de resultados','',
    'Duración: 4:30. El MP4 no contiene voz ni música. Los textos visibles resumen la evidencia; este guion contiene la narración sugerida.',
    'Reproduce a pantalla completa y narra a ritmo tranquilo. Puedes pausar. Los clips reutilizan predicciones guardadas y no son inferencia en vivo.','']
srt=[]
for i,sc in enumerate(scenes):
    sc['start_seconds']=elapsed
    script += [f"## {timecode(elapsed)}–{timecode(elapsed+sc['seconds'])} · {sc['title']}",'',sc['narration'],'',f"Evidencia: `{sc['source']}`",'']
    srt += [str(i+1),f"{srt_time(elapsed)} --> {srt_time(elapsed+sc['seconds'])}",sc['narration'],'']
    elapsed+=sc['seconds']
script += ['## Alcance y atribución','',
    'Los porcentajes provienen de los snapshots existentes. No se ejecutaron modelos, entrenamientos ni evaluadores para generar este video.',
    'Las escenas cualitativas son ejemplos seleccionados para explicación, no una estimación de calidad global. No se muestran anotaciones GT en los clips.',
    'Material visual: ejemplos de LV-VIS conservados en el proyecto. Mantener las atribuciones y condiciones descritas en THIRD_PARTY_NOTICES.md; revisar permisos antes de publicar el video.',
    'La presentación explica resultados; no sustituye una grabación de pantalla del notebook si la rúbrica la exige expresamente.']
(OUT/'guion_narracion.md').write_text('\n'.join(script))
(OUT/'narracion_opcional.srt').write_text('\n'.join(srt))
provenance={'width':W,'height':H,'fps':FPS,'duration_seconds':elapsed,'audio':False,'scenes':scenes,
    'source_sha256':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [ROOT/'results/observed/summary.json',ROOT/'results/observed/final_summary.json',ROOT/'results/observed/weighted_ap.json',ROOT/'results/observed/unmatched_diagnostics_v1.json',ROOT/'results/exploratory/dev_confidence_v1/review_original_holdout_17.mp4']},
    'models_executed':False,'holdout_reexecuted':False}
(OUT/'video_provenance.json').write_text(json.dumps(provenance,indent=2,ensure_ascii=False))
print('PREVIEWS_READY',elapsed,flush=True)

if __name__=='__main__':
    import sys
    if '--preview' in sys.argv:raise SystemExit(0)
    output=OUT/'presentacion_resultados_sin_voz.mp4'
    writer=cv2.VideoWriter(str(output),cv2.VideoWriter_fourcc(*'avc1'),FPS,(W,H))
    assert writer.isOpened(),'H.264 encoder unavailable'
    capture=cv2.VideoCapture(str(ROOT/'results/exploratory/dev_confidence_v1/review_original_holdout_17.mp4'))
    clip=[]
    while True:
        ok,f=capture.read()
        if not ok:break
        clip.append(Image.fromarray(cv2.cvtColor(f,cv2.COLOR_BGR2RGB)))
    capture.release(); assert len(clip)==20
    elapsed=0
    for i,im in enumerate(frames):
        sc=scenes[i]; prepared={}
        for sec in range(sc['seconds']):
            # Only actual footage changes; graph values are never animated or interpolated.
            if i==12:
                idx=min(sec*5,19) if sec<4 else 10
                phase='Reproducción original · 5 FPS' if sec<4 else 'Pausa de análisis · frame 11/20'
                if idx not in prepared:
                    v=im.copy();v.paste(clip[idx].resize((1824,684),Image.Resampling.LANCZOS),(48,230));prepared[idx]=v
                v=prepared[idx].copy();text(v,phase,1280,45,23,TEAL,True)
            elif i==11 and sec>=6:v=focus.copy()
            else:v=im.copy()
            d=ImageDraw.Draw(v)
            d.rectangle((0,1072,int(W*(elapsed+sec)/sum(s['seconds'] for s in scenes)),H),fill=TEAL)
            arr=cv2.cvtColor(np.asarray(v),cv2.COLOR_RGB2BGR)
            for _ in range(FPS):writer.write(arr)
        elapsed+=sc['seconds']
        print(f"SCENE {i+1}/16 {sc['title']}",flush=True)
    writer.release()
    c=cv2.VideoCapture(str(output));assert c.isOpened()
    assert int(c.get(cv2.CAP_PROP_FRAME_COUNT))==elapsed*FPS
    assert (int(c.get(3)),int(c.get(4)))==(W,H)
    c.release()
    provenance['output_sha256']=hashlib.sha256(output.read_bytes()).hexdigest()
    provenance['output_bytes']=output.stat().st_size
    (OUT/'video_provenance.json').write_text(json.dumps(provenance,indent=2,ensure_ascii=False))
    print('VIDEO_COMPLETE',str(output),elapsed,output.stat().st_size,flush=True)
