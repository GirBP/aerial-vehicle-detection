"""The summary, reproducible counts, figures and clips consume saved predictions only."""
import csv, json, os, sys, shutil, zipfile, math, html, io
from pathlib import Path
import cv2, numpy as np
from avd.common import ROOT, FRAMES, LABELS, VIDEOS, EVAL_CLIPS as CLIPS, BAND_NAMES as BANDS, load_json as read, sha256
from avd.images import read_image
from avd.distance import view_of,bands_of
from avd.tiles import to_working_size
from avd import tracks,draw
from avd.metrics import evaluate
from render_demo import write_video
from final_table import table
NAMES={'kd':'Wide · KD x','control':'Wide · без KD','m_then_x':'Wide · KD m → x','g1':'G1 · зовнішні дані'}
BAND=['0–200 м','200–400 м']
GROUP={'all':'Разом','eval':'Eval','eval2':'Eval2'}
def num(v,d=3):
    return 'N/A' if v is None else f'{v:.{d}f}'.replace('.',',')
def pct(v):
    return 'N/A' if v is None else num(v*100,1)+'%'
def diff(a,b):
    return 'N/A' if a is None or b is None else f'{a-b:+.3f}'.replace('.',',')
def make_video(e,c,dest):
    meta=read(FRAMES/c/'meta.json')
    data=read(e.prediction_file('kd',c,True))['frames']
    fps=meta['native_fps']
    indices=sorted(map(int,data))[:round(12*fps)]
    def gen():
        for i,img in tracks.video_frames(VIDEOS/(c+'.mp4'),indices):
            v=data[str(i)];pr=[r for r in v['pred'] if r[4]>=e.CONF['kd']]
            a=draw.video_size(img.shape[1],img.shape[0],1280)
            scale=v['scale'];x=a[0]/(img.shape[1]*scale);y=a[1]/(img.shape[0]*scale)
            fr=draw.frame_number(i/fps,1,meta['n'])
            colors=[draw.BAND_COLOURS[b] if b is not None else draw.GREY for b in bands_of(pr,view_of(c,f'{fr:05d}.jpg',scale))]
            boxes=[[r[0]*x,r[1]*y,r[2]*x,r[3]*y] for r in pr]
            small=cv2.resize(img,a,interpolation=cv2.INTER_AREA)
            yield draw.add_legend(draw.draw_boxes(small,boxes,colors),[('0-200 m',draw.BLUE),('200-400 m',draw.ORANGE),('>=400 m',draw.GREY)])
    count=write_video(gen(),dest,fps)
    check=cv2.VideoCapture(str(dest))
    ok,_=check.read()
    check.release()
    e.need(count==len(indices) and ok,'Cannot encode H.264')
def media(e):
    dest=e.FINAL/'demo'
    dest.mkdir(exist_ok=True,parents=True)
    for c in CLIPS:
        ref=read(LABELS/(c+'.json'))
        pred=read(e.prediction_file('kd',c,False))['frames']
        summary={}
        for n in draw.pick_evenly(sorted(pred),4):
            im,scale=to_working_size(read_image(FRAMES/c/n))
            gt=[[v*scale for v in row[:4]] for row in ref[n]]
            p=[r for r in pred[n]['pred'] if r[4]>=e.CONF['kd']]
            im,counts=draw.side_by_side(im,gt,p)
            summary[n]=counts
            e.need(cv2.imwrite(str(dest/(c+'_'+n)),im,[cv2.IMWRITE_JPEG_QUALITY,92]),'Cannot write JPG')
        e.put(dest/(c+'_stills.json'),{'scope':'illustration, all ranges including beyond 400 m','frames':summary})
        make_video(e,c,dest/(c+'.mp4'))
    print('✓ Кадри з розміткою та відео з готових прогнозів.')
def rowset(e):
    rows=[]
    for m in e.MODES:
        met=read(e.folder(m)/'metrics.json')
        times=read(e.folder(m)/'ttfd.json')
        for doc in [met,times]:
            e.need(doc['decision_sha256']==sha256(e.folder(m)/'decision.json') and doc['conf']==e.CONF[m],'Result receipt mismatch')
        (e.folder(m)/'table.md').write_text(table(met,times))
        for c in GROUP:
            score=met['clips'][c]
            for b in BANDS:
                x=score[b];t=times['clips'][c]['bands'][b]
                den=2*x['tp']+x['fp']+x['fn']
                rows.append(dict(model=m,clip=c,band=b,conf=e.CONF[m],frames=score['_meta']['n_frames'],
                    gt=x['n_gt'],tp=x['tp'],fp=x['fp'],fn=x['fn'],recall=x['detection_rate'],precision=x['precision'],
                    fp_per_min=x['false_alarms_task_formula'],f1=2*x['tp']/den if den else None,
                    ap50_both_bands=score['ap50_both_bands'],ttfd_mean_s=t['ttfd_mean_s'],ttfd_median_s=t['ttfd_median_s'],
                    tracks=t['tracks'],never=t['tracks_never_detected'],detected=t['tracks']-t['tracks_never_detected'],
                    with_track=t['with_track'],coverage=t['coverage']))
    return rows
def csvout(rows,path):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def make_figure(rows,dest):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    fig,axes=plt.subplots(2,3,figsize=(12,5.8),layout='constrained')
    fig.suptitle('Eval та Eval2   /   порівняння за відстанню',fontsize=16,fontweight='bold')
    for i,b in enumerate(BANDS):
        items=[x for x in rows if x['clip']=='all' and x['band']==b]
        for j,(field,title) in enumerate([('recall','Повнота'),('precision','Точність'),('fp_per_min','Хибні тривоги за хвилину')]):
            ax=axes[i][j]
            lim=1 if j!=2 else max(1,*[x[field] for x in items])
            ax.set_xlim(0,1.35*lim)
            ax.set_yticks(range(4),[NAMES[x['model']] if not j else '' for x in items],fontsize=10)
            for y,(x,col) in enumerate(zip(items,['#077869','#94a9ba','#5076a3','#c58c41'])):
                v=x[field]
                if v is not None:ax.barh(y,v,color=col,height=.54)
                ax.text((v or 0)+.023*lim,y,num(v,1 if j==2 else 3),va='center',fontsize=10)
            ax.set_title(BAND[i]+' · '+title,loc='left',fontsize=11,pad=8)
            ax.set_ylim(3.65,-.65)
            ax.set_xticks([])
            ax.tick_params(axis='y',length=0);ax.spines[:].set_visible(False)
    fig.savefig(dest,dpi=165,bbox_inches='tight')
    plt.close(fig)
def texts(e,rows,dest):
    data={(r['model'],r['clip'],r['band']):r for r in rows}
    kd=[data['kd','all',b] for b in BANDS]
    val=read(e.OUT/'validation.json')
    audit=read(e.OUT/'reference_audit.json')
    lock=read(e.LOCK)
    share=sum(data['kd','eval2',b]['gt'] for b in BANDS)/sum(x['gt'] for x in kd)
    report=['# Виявлення транспорту з повітря','',
        '## Дані · Data','',
        'Навчання на 91 кадрі з Pexels [A](https://www.pexels.com/video/8968356/), [B](https://www.pexels.com/video/5382494/), [C](https://www.pexels.com/video/8457857/) і [D](https://www.pexels.com/video/3405804/). Один клас vehicle. На [Eval](https://www.pexels.com/video/32179597/) усі автомобілі за оцінкою ближчі за 200 м. Для другої смуги додано [Eval2](https://www.pexels.com/video/31108973/). Обидва контрольні записи зарезервовано для розмітки та фінального вимірювання.','',
        '## Розмітка · Labels','',
        'Початкові рамки запропонували моделі. Ми використали YOLO-World, YOLO26x, OWLv2 та перевірку фрагментів мовними моделями. На 24 навчальних кадрах людина зберегла 283 рамки, виправила 22, вилучила 33 й додала 314. На інших 67 кадрах правило прийняло 1 159 рамок. На Eval виправлено 6 і додано 9.','',
        'На Eval2 повторна перевірка ШІ з 4 559 початкових рамок залишила 4 444, виправила 83, вилучила 32 і додала 7 447. Людина вирішила 41 спірний випадок і прийняла 156 додаткових рамок. З 28 кадрів 27 підтверджено разом, без індивідуальної ручної перевірки кожної рамки. Всього 12 130 рамок.','',
        '## Навчання · Training','',
        'Wide має 474 131 параметр разом із замороженими. Скорочена мережа з рівнями P2–P4 спрямовує більше каналів у ранні шари. Фіналіст навчався з нуля на 569 фрагментах 640 × 640, 40 епох, batch 12, seed 0. Дистиляція ознак від замороженого YOLO26x із зображенням удвічі більшого розміру та коефіцієнтом 5. У готовому детекторі немає вчителя й адаптерів.','',
        f'За чотирма розбиттями з відкладеним цілим відео на A–D середнє F1 двох смуг становило {num(val["kd"]["F1"])} проти {num(val["control"]["F1"])} без дистиляції. До тесту зафіксовано останню епоху, поріг 0,11 і довгу сторону 1 920 пікселів. [Ваги](weights/vehicle_wide.pt) · [Запуск](RUN.md).','',
        '## Умови вимірювання · Eval setup','',
        'Відстань оцінюємо з розміру та форми рамки, кута нахилу, поля зору 73° вздовж довгої сторони й габаритів 4,5 × 1,8 × 1,5 м. Це наближення, особливо для вантажівок та частково видимих авто. За спаданням упевненості зіставляємо по одній рамці при IoU ≥ 0,5. Збіг зараховуємо у смузі еталона, зайвий прогноз у смузі самого прогнозу. Збіги з еталоном від 400 м ігноруємо.','',
        'За 1 кадру/с повнота дорівнює TP/(TP+FN), точність TP/(TP+FP), хибні тривоги за хвилину FP × 60 / кількість кадрів. AP@0,5 об’єднує обидві смуги, нижня межа впевненості 0,01. Час до першого виявлення (TTFD) відлічуємо від першого входу ID у смугу до першого збігу в ній на повній частоті. Середнє й медіана враховують знайдені треки. Для решти вказуємо кількість пропусків.','',
        '## Результати · Results','',
        '| Відео | Метри | TP / FP / FN | Повнота | Точність | FP/хв | TTFD, с · сер. / мед. | Знайдено треків |',
        '|---|---|---:|---:|---:|---:|---:|---:|']
    for c in GROUP:
        for b,band in zip(BANDS,BAND):
            r=data['kd',c,b]
            report.append(f'| {GROUP[c]} | {band} | {r["tp"]} / {r["fp"]} / {r["fn"]} | {num(r["recall"])} | {num(r["precision"])} | {num(r["fp_per_min"],1)} | {num(r["ttfd_mean_s"])} / {num(r["ttfd_median_s"])} | {r["detected"]}/{r["tracks"]} |')
    report+=['','**AP@0,5** · '+' · '.join(GROUP[c]+' '+num(data['kd',c,BANDS[0]]['ap50_both_bands']) for c in GROUP)+'. N/A означає порожній знаменник або відсутність виявлених треків.','',
        f'Рахуємо з сум TP, FP, FN. На Eval2 припадає {pct(share)} еталонних появ у двох смугах. На далекій смузі з треками зіставлено {kd[1]["with_track"]} із {kd[1]["gt"]} рамок ({pct(kd[1]["coverage"])}). YOLO26x і BoT-SORT формують наближений еталон часу. Той самий учитель брав участь у дистиляції, а простіші випадки можуть бути представлені частіше. Для решти метрик враховано всі перевірені рамки в обох смугах.','',
        '[Демонстрація](results/final/demo/eval.mp4) · [Кадри з еталоном і прогнозом](results/final/demo/) · [Детальні показники](results/final/table.md)','',
        '## Наступні кроки · What next','',
        'Перевірити стабільність на кількох seed і вручну простежити незалежну вибірку далеких машин. Наступну версію перевіряти на нових сценах. Модель для подання залишено такою, як визначили на A–D.','',
        'Для підготовки коду, розмітки й аналізу використано Claude Code, Codex та Gemini. Робота перевищила орієнтир у 8 годин. Сукупний час автора не фіксувався. Окремий дослід із зовнішніми знімками G1 не впливав на вибір чи навчання основного детектора.']
    (ROOT/'README.md').write_text('\n'.join(report)+'\n')
    analysis=['# Порівняння на контрольних відео','',
        'Усі пороги вибрано на A–D, основною моделлю зафіксовано Wide з дистиляцією від YOLO26x. G1 є окремим дослідом із зовнішніми аерофото Open Images та ортофото. Різниця G1 з іншими моделями включає різницю даних. Усі інші варіанти порівнюються на однакових 569 навчальних фрагментах.','',
        '![Порівняння за відстанню](bands.png)','',
        '## Порівняння із моделлю без KD','']
    for m in ('kd','m_then_x'):
        ap=data[m,'all',BANDS[0]]['ap50_both_bands']
        analysis.append('**'+NAMES[m]+'** · зміна AP@0,5 на обох смугах '+diff(ap,data['control','all',BANDS[0]]['ap50_both_bands'])+'.')
        for b,name in zip(BANDS,BAND):
            a=data[m,'all',b];base=data['control','all',b]
            analysis.append(f'- {name} · Δ повноти {diff(a["recall"],base["recall"])} · Δ точності {diff(a["precision"],base["precision"])} · Δ FP/хв {diff(a["fp_per_min"],base["fp_per_min"])} · Δ F1 {diff(a["f1"],base["f1"])}.')
        analysis+=['']
    analysis+=['Позитивна зміна FP/хв означає більше хибних тривог. Одне початкове значення генератора випадкових чисел не дає оцінити розкид між навчаннями. Порівнювати час слід разом із кількістю пропущених треків та покриттям.','']
    for c in GROUP:
        analysis+=['## '+GROUP[c],'','| Модель | Поріг | AP@0,5 | F1 до 200 м | F1 200–400 м |','|---|---:|---:|---:|---:|']
        for m in e.MODES:
            a,b=[data[m,c,band] for band in BANDS]
            analysis.append(f'| {NAMES[m]} | {num(a["conf"],2)} | {num(a["ap50_both_bands"])} | {num(a["f1"])} | {num(b["f1"])} |')
        for b,name in zip(BANDS,BAND):
            analysis+=['','### '+name,'','| Модель | TP / FP / FN | Повнота | Точність | FP/хв | TTFD сер. / мед., с | Пропущені треки | Покриття |','|---|---:|---:|---:|---:|---:|---:|---:|']
            for m in e.MODES:
                a=data[m,c,b]
                analysis.append(f'| {NAMES[m]} | {a["tp"]} / {a["fp"]} / {a["fn"]} | {num(a["recall"])} | {num(a["precision"])} | {num(a["fp_per_min"],1)} | {num(a["ttfd_mean_s"])} / {num(a["ttfd_median_s"])} | {a["never"]}/{a["tracks"]} | {pct(a["coverage"])} |')
        analysis+=['']
    analysis+=['## Походження та перевірки','',
        'Студенти проходять 40 епох. Для m → x працює YOLO26m на епохах 1–20 і YOLO26x на 21–40. Кожен конфігурований поріг максимізує середнє двох F1 на A–D. Для G1 використано один масштаб та окреме калібрування на A–D. Внутрішні predictions.json у папці training містять прогнози на побачених кадрах, їх не використовують для оцінювання.','',
        '| Модель | Хв навчання | Однаковий старт із KD x | Однакові батчі | Те саме середовище | Відновлень |','|---|---:|---|---|---|---:|']
    for m,t in lock['training_checks'].items():
        vals=['так' if t[k] else 'ні' for k in ('initial_weights','batch_fingerprints','environment')]
        analysis.append('| '+NAMES[m]+' | '+num(t['seconds']/60,1)+' | '+' | '.join(vals)+' | '+str(t['recoveries'])+' |')
    analysis+=['','Якщо середовище чи порядок батчів відрізнялися, внесок самої дистиляції ізолювати складніше. Файли рішення і ваг прив’язані до контрольних сум. N/A позначає відсутній знаменник або відсутність виявлених треків. Два відео показують поведінку в цих сценах і не дають загальної гарантії для інших польотів.']
    (dest/'comparison.md').write_text('\n'.join(analysis)+'\n')
def publish(e):
    dest=ROOT/'report'
    dest.mkdir(exist_ok=True)
    for m in e.MODES:e.check_decision(m)
    rows=rowset(e)
    csvout(rows,dest/'comparison.csv')
    e.put(dest/'comparison.json',rows)
    make_figure(rows,dest/'bands.png')
    texts(e,rows,dest)
    media(e)
    for m in e.MODES:
        a=[r for r in rows if r['model']==m and r['clip']=='all']
        print(NAMES[m],' AP@0.5',num(a[0]['ap50_both_bands']),' F1',*[num(r['f1']) for r in a])
    def tree(p):
        return [f for f in (ROOT/p).rglob('*') if f.is_file() and '__pycache__' not in f.parts and not f.name.startswith('.') and f.suffix not in ('.pyc','.cache','.part')]
    common=[ROOT/n for n in ['README.md','requirements.txt','RUN.md','infer.py','recount.py','weights/vehicle_wide.pt',
              'results/kd/selection.json','results/validation.json','results/reference_audit.json','evidence/label_accounting.md',
              'data/golden.json','colab/kd_train.py','colab/requirements-colab.txt']]
    for p in ('src','configs','results/final','data/labels','data/tracks','data/review','evidence/kd_none_s0'):
        common+=tree(p)
    common+=list((ROOT/'data/frames').glob('*/meta.json'))
    # Preserve the original, byte-identical A–D package as individual repository files.
    manifest=ROOT/'MANIFEST.json'
    common.append(manifest)
    for name,expected in read(manifest)['files'].items():
        f=ROOT/name
        e.need(f.is_file() and sha256(f)==expected,'Release file mismatch '+name)
        common.append(f)
    complete=common+tree('evidence')+tree('weights')+tree('results')+tree('report')+tree('overlay')
    complete+=[ROOT/f for f in ('train_full.py','experiment.py','report.py','parts.json')]
    for c in CLIPS:complete+=tree('data/frames/'+c)
    if (ROOT/'AVD_Final.ipynb').exists():complete.append(ROOT/'AVD_Final.ipynb')
    # The original input bundles remain beside the notebook, separate from the compact submission.
    sums={}
    for name,files in [('submission.zip',common),('full_comparison.zip',complete)]:
        output=ROOT.parent/name
        e.pack(output,files,name)
        with zipfile.ZipFile(output) as z:
            e.need(z.testzip() is None and all(f in z.namelist() for f in ('README.md','weights/vehicle_wide.pt','results/final/demo/eval.mp4')),'Bad output package')
        e.transfer(output,e.DRIVE/name)
        sums[name]=sha256(output)
        print('✓',name,round(output.stat().st_size/2**20,1),'MiB')
    for p in [ROOT/'README.md',*tree('report'),e.FINAL/'demo/eval.mp4',e.FINAL/'demo/eval2.mp4',e.FINAL/'table.md',e.weight('kd')]:
        e.transfer(p,e.DRIVE/p.name)
        sums[p.name]=sha256(p)
    e.put(e.DRIVE/'DONE.json',dict(release=e.RELEASE,sha256=sums,finished=e.now(),protocol_sha256=sha256(e.LOCK)))
    e.status('complete','Готово. Архіви записано, контрольні суми звірено.')

