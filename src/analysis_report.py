"""Generate a traceable Russian report from a completed Colab experiment."""
import base64, collections, html, json
from pathlib import Path
from os.path import relpath
from datetime import datetime
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import folium
from mapping import create_map
from trajectory import load_tracks, analyze, bearing, distance


def save_map(cases,path):
    m=create_map(location=[55,40],zoom_start=4)
    for name,a in cases.items():
        rr=a['rows']; coords=[[r['latitude'],r['longitude']] for r in rr]
        layer=folium.FeatureGroup(name=name,show=True)
        # Mark individual observations; avoid drawing lines across >300s gaps.
        for i in range(1,len(rr)):
            dt=(datetime.fromisoformat(rr[i]['time'])-datetime.fromisoformat(rr[i-1]['time'])).total_seconds()
            if dt<=300:folium.PolyLine(coords[i-1:i+1],color='#0072B2' if 'Манёвр' in name else '#D55E00',weight=3).add_to(layer)
        for i,p in enumerate(coords):folium.CircleMarker(p,radius=3,tooltip=f'{i}: {rr[i]["time"]}',color='#333333').add_to(layer)
        layer.add_to(m)
    folium.LayerControl().add_to(m)
    m.fit_bounds([p for a in cases.values() for p in [[r['latitude'],r['longitude']] for r in a['rows']]])
    m.save(str(path))


def run(output='outputs/colab', report_dir='docs/practice'):
    out = Path(output)
    rep = Path(report_dir)
    rep.mkdir(parents=True, exist_ok=True)
    metrics=json.loads((out/'metrics.json').read_text()); prod=out/'production'
    summary=pd.read_csv(prod/'track_summary.csv'); manifest=json.loads((prod/'manifest.json').read_text())
    cases={}; label_counts={}; full_evaluation=[]
    for label,source in [(0,'CorrectData'),(1,'DefectedData')]:
        tracks=load_tracks(f'data/examples/{source}.json');label_counts[source]=len(tracks)
        candidates=[]
        for key,rr in tracks.items():
            a=analyze(rr);f=a['features'];full_evaluation.append(dict(label=label,**f))
            if len(a['rows'])<8:continue
            if label:
                # Show the local defect clearly, retaining the original flight identity.
                rr=a['rows']; width=min(12,len(rr))
                local=[analyze(rr[j:j+width]) for j in range(len(rr)-width+1)]
                a=max(local,key=lambda q:(q['features'].get('saw_count',0),q['features'].get('sharp_fraction',0)))
                f=a['features']
                score=f.get('saw_count',0)*5+f.get('sharp_fraction',0)*10
            else:
                r=a['rows'];lat=np.array([p['latitude'] for p in r]);lon=np.array([p['longitude'] for p in r])
                b=bearing(lat[:-1],lon[:-1],lat[1:],lon[1:]);turn=(np.diff(b)+180)%360-180
                # Find a sustained one-direction turn, avoiding a single reversing point.
                score=0; best_a=None
                for j in range(max(0,len(turn)-10)):
                    w=turn[j:j+10];magnitude=abs(w.sum());coherence=abs(w.sum())/max(np.abs(w).sum(),1)
                    if not (coherence>.8 and 45<magnitude<160 and magnitude>score):continue
                    if np.abs(w).max()>35 or (np.abs(w)>=5).sum()<4:continue
                    candidate=analyze(a['rows'][j:j+13]);cf=candidate['features']
                    if candidate['prediction'] or cf['mismatch_fraction']>.05 or cf['max_speed_mps']>330:continue
                    q=candidate['rows'];la=np.array([p['latitude'] for p in q]);lo=np.array([p['longitude'] for p in q])
                    steps=distance(la[:-1],lo[:-1],la[1:],lo[1:]);chord=distance(la[0],lo[0],la[-1],lo[-1])
                    if steps.min()<100 or steps.sum()/max(chord,1)<1.05:continue
                    score=magnitude;best_a=candidate
                if best_a is None:continue
                a=best_a;f=a['features']
            candidates.append((score,key,a))
        if candidates:
            _,key,a=max(candidates,key=lambda v:v[0]);a['id']=key[0];a['source']=source
            cases['Пилообразный фрагмент' if label else 'Манёвр из корректного примера']=a
    if len(cases)<2:raise RuntimeError('Недостаточно примеров для аналитического сравнения')
    (rep/'cases.json').write_text(json.dumps(cases,ensure_ascii=False,indent=2))
    save_map(cases,rep/'cases_map.html')
    for i,(name,a) in enumerate(cases.items()):save_map({name:a},rep/f'case_{i+1}_map.html')
    fig,axes=plt.subplots(2,2,figsize=(12,9),layout='constrained')
    for col,(name,a) in enumerate(cases.items()):
        rr=a['rows'];lat=np.array([r['latitude'] for r in rr]);lon=np.array([r['longitude'] for r in rr]);t=np.array([(datetime.fromisoformat(r['time'])-datetime.fromisoformat(rr[0]['time'])).total_seconds() for r in rr]);
        x=(lon-lon[0])*111.195*np.cos(np.radians(lat.mean()));y=(lat-lat[0])*111.195
        axes[0,col].plot(x,y,'o-',color='#0072B2' if col==0 else '#D55E00',markersize=4)
        axes[0,col].scatter(x[0],y[0],marker='s',s=80,color='black',label='Начало')
        axes[0,col].set(title=name,xlabel='Восток относительно начала, км',ylabel='Север относительно начала, км');axes[0,col].axis('equal');axes[0,col].legend()
        v=distance(lat[:-1],lon[:-1],lat[1:],lon[1:])/np.diff(t)
        reported=np.array([r.get('groundSpeed_Kts',0) or 0 for r in rr])*.514444
        axes[1,col].plot(t[1:],v,'o-',label='По координатам');axes[1,col].plot(t,reported,'--',label='Переданная скорость')
        axes[1,col].set(xlabel='Время от начала, с',ylabel='Скорость, м/с');axes[1,col].legend();axes[1,col].grid(alpha=.2)
    fig.savefig(rep/'cases.png',dpi=170);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(11,4.5),layout='constrained')
    for ax,cm,title in zip(axes,[metrics['rules_confusion_same_test'],metrics['confusion_matrix']],['Физические правила','Правила и сеть на GPU']):
        cm=np.array(cm);ax.imshow(cm,cmap='Blues',vmin=0)
        for (i,j),n in np.ndenumerate(cm):ax.text(j,i,str(n),ha='center',va='center',color='white' if n>cm.max()/2 else 'black',fontsize=16)
        ax.set(xticks=[0,1],yticks=[0,1],xticklabels=['Корректный','Некорректный'],yticklabels=['Корректный','Некорректный'],title=title,xlabel='Предсказание',ylabel='Эталон')
    fig.savefig(rep/'confusion_comparison.png',dpi=170);plt.close(fig)
    # Static, readable flowchart; the criteria are also given in text below.
    fig,ax=plt.subplots(figsize=(11,8));ax.axis('off')
    nodes=[(.5,.93,'JSON → группировка по id и origin_time'),(.5,.79,'Проверка обязательных полей\nСортировка времени, учёт дубликатов'),(.5,.61,'Отбор: ≥30 точек, ≥300 с, ≥10 км\nПропуск ≤300 с; корректные значения'),(.15,.41,'Не прошёл отбор\nrejected.json'),(.67,.41,'Скорость, высота, возвратный выброс, пила\nи GPU-классификатор окон из 8 точек'),(.47,.16,'Есть признаки ошибки\nincorrect.json'),(.87,.16,'Нет признаков ошибки\ncorrect.json')]
    for x,y,text in nodes:ax.text(x,y,text,ha='center',va='center',fontsize=11,bbox=dict(boxstyle='round,pad=.6',fc='#eef3f7',ec='#334155'),transform=ax.transAxes)
    for i,j in [(0,1),(1,2),(2,3),(2,4),(4,5),(4,6)]:
        x1,y1=nodes[i][:2];x2,y2=nodes[j][:2]
        ax.annotate('',xy=(x2,y2+.045),xytext=(x1,y1-.045),xycoords='axes fraction',arrowprops=dict(arrowstyle='->',color='#334155'))
    fig.savefig(rep/'algorithm.png',dpi=170);plt.close(fig)
    counts=summary.category.value_counts().to_dict(); cm=np.array(metrics['confusion_matrix']);r=metrics['report']
    rules_cm = np.array(metrics['rules_confusion_same_test'])
    z=1.959963984540054; n=cm[1].sum(); phat=cm[1,1]/n
    center=(phat+z*z/(2*n))/(1+z*z/n); half=z*np.sqrt(phat*(1-phat)/n+z*z/(4*n*n))/(1+z*z/n)
    recall_interval=(center-half,center+half)
    rejection=collections.Counter(reason for s in summary.rejection.dropna() for reason in s.split(';'))
    complete=(summary.start_height_m<1000)&(summary.end_height_m<1000)
    sizes=pd.DataFrame(full_evaluation).groupby('label').n_points.describe()
    size_table=sizes.to_string(float_format=lambda x:f'{x:.1f}')
    per_file=summary.groupby(['source','category']).size().unstack(fill_value=0)
    per_file.to_csv(rep/'file_counts.csv');pd.DataFrame(rejection.items(),columns=['reason','tracks']).to_csv(rep/'rejections.csv',index=False)
    detail=[]
    for name,a in cases.items():
        f=a['features'];detail.append(f"{name}: id `{a['id']}`, {len(a['rows'])} точек, {f['duration_s']:.0f} с; максимальная скорость по координатам {f['max_speed_mps']:.1f} м/с; доля расхождений скоростей выше 100 м/с {f['mismatch_fraction']:.1%}; число чередующихся резких поворотов {f['saw_count']}.")
    production_map = Path(relpath(prod / 'map.html', rep)).as_posix()
    report=f'''# Классификация траекторий полёта воздушных судов

[Открыть ноутбук из GitHub в Colab](https://colab.research.google.com/github/arttr1/classification-of-aircraft-trajectories/blob/main/notebooks/flight_classification_colab.ipynb) · [Исходная копия на Google Drive](https://colab.research.google.com/drive/1dBorNnvlG9iXB8jnzQLTK-hqOQxORk89)

## Постановка задачи

Нужно отобрать записи, пригодные для анализа, и разделить оставшиеся траектории на корректные и некорректные. Под некорректностью понимается ошибка записи движения. Сам по себе необычный маршрут или разворот самолёта не считается ошибкой.

Для контекста изучены предоставленные презентация «Моя презентация по теме» и пояснения к слайдам. На слайдах 18–23 описаны дефекты треков, ручная разметка и классификация фрагментов. Идея анализа коротких участков использована в этой работе. Показатели прежней LSTM и сведения о её внедрении относятся к работе автора презентации и не являются результатами данного эксперимента.

## Данные

Обработано {len(manifest['files'])} сырых файлов: {sum(f['tracks'] for f in manifest['files']):,} записей рейсов и {sum(f['points'] for f in manifest['files']):,} наблюдений. Единица группировки — пара `id`, `origin_time` внутри исходного файла. Рейсы из разных файлов не объединяются. Размеченные источники: {label_counts['CorrectData']} корректных объектов и {label_counts['DefectedData']} ошибочных объектов. Метки взяты из названий предоставленных файлов, независимую повторную разметку всего набора работа не выполняет.

Точки включают время, широту, долготу, высоту в футах и путевую скорость в узлах. Алгоритм переводит высоту в метры (×0,3048), скорость в м/с (×0,514444). `verticalSpeed` не используется: единицы этого поля в локальной схеме отдельно не подтверждены. Вертикальная скорость рассчитывается по изменению высоты и времени. Нулевая высота допустима; строка `NULL` считается отсутствующим значением. Тип высоты в JSON не указан, поэтому её нельзя автоматически приравнять к высоте над землёй.

Порядок строк в исходных файлах может быть обратным. Алгоритм сортирует точки по времени. `Russia0502.json` содержит словарь рейсов; загрузчик также поддерживает массив точек. Исходные файлы не изменяются. Их SHA-256 и параметры обработки записаны в `production/manifest.json`.

Разметка имеет заметное смещение: ошибочные объекты обычно намного короче корректных. Статистика числа точек по классам (0 — корректный, 1 — некорректный):

```
{size_table}
```

Длина полного трека не входит в признаки сети. Окна имеют одинаковую длину 8 точек. Это уменьшает прямую утечку через длину, но не устраняет различия в способе сбора примеров и в числе окон. Из оценки модели исключены {metrics['excluded_short_examples']} объектов короче 8 точек. Их список сохранён отдельно.

## Отличие манёвра от выброса

При обычном развороте направление меняется согласованно на последовательности точек. Вычисленная скорость остаётся сопоставимой с переданной путевой скоростью. У случайного выброса часто наблюдается уход в сторону и быстрый возврат. Пилообразный дефект даёт чередование поворотов влево и вправо на коротких интервалах. Угол поворота сам по себе недостаточен: самолёт может выполнять заход, ожидание или реальный манёвр.

{chr(10).join(detail)}

![Примеры траекторий и сравнение скоростей](cases.png)

Статические планы показывают смещения относительно первой точки в локальном приближении; это не точная геодезическая проекция. Геодезическое расстояние для признаков считается по сфере радиусом 6371008,8 м. Карты с географической подложкой: [сравнение](cases_map.html), [пример 1](case_1_map.html), [пример 2](case_2_map.html). Выбор примеров иллюстративный: их нашли по форме движения, а не случайной выборкой. Численные критерии и известная метка поддерживают разбор, но не доказывают причину ошибки приёма. Из трека нельзя установить, вызван ли дефект помехой, источником данных или обработкой.

## Предварительный отбор

Трек проходит отбор при числе уникальных временных меток не менее 30, длительности не менее 300 с, суммарном пути не менее 10 км и отсутствии временных пропусков больше 300 с. Все обязательные время, координаты и высоты должны иметь допустимые значения. Широта лежит в [−90;90], долгота в [−180;180]. Идентичные временные метки учитываются один раз при расчёте признаков; противоречивые координаты или высоты в один момент исключают трек. Экспорт сохраняет исходные записи, включая дубликаты, чтобы решение можно было проверить.

Дополнительный режим `complete_only=True` требует высоты обоих концов ниже 1000 м. В основном запуске он отключён: неполный по взлёту и посадке фрагмент всё ещё может быть полезен для оценки движения. Среди всех треков условию концов соответствуют {int(complete.sum())}; среди прошедших основной отбор — {int((complete & (summary.category!='rejected')).sum())}. Даже выполнение этого условия не гарантирует сохранность всего рейса, особенно на высокогорных аэродромах.

Причины исключения могут пересекаться. Число треков по причинам: {dict(rejection)}. Исключённые записи сохраняются в `rejected.json`, а не смешиваются с ошибками движения.

## Правила классификации

1. Рассчитать расстояния соседних точек по формуле гаверсинуса и разделить на положительную разность времени. Скорость выше 400 м/с даёт признак ошибки.
2. Рассчитать абсолютное изменение высоты за секунду. Значение выше 80 м/с даёт признак скачка высоты.
3. Для тройки точек проверить возвратный выброс: оба интервала не больше 60 с, оба соседних перемещения больше 100 м, отношение пути через среднюю точку к прямому расстоянию больше 3, невязка средней точки относительно интерполяции соседних больше 1000 м.
4. Для пилы проверить чередование поворотов с модулем угла больше 35° и серией не менее четырёх чередований. Дополнительно более 5% допустимых сегментов должны иметь расхождение рассчитанной и переданной скорости больше 100 м/с. Проверка использует интервалы до 60 с и перемещения больше 100 м; сравнение скоростей — переданные скорости обоих концов выше 30 м/с.
5. Если физические правила не сработали, использовать оценку нейросети. Итоговый класс некорректный, если сработало хотя бы одно правило либо оценка сети достигла выбранного на валидации порога.

Все пороги — инженерная гипотеза для данного набора, а не ограничения лётной годности всех типов воздушных судов. Флаг «корректный» означает отсутствие обнаруженной ошибки по этим критериям.

![Схема обработки](algorithm.png)

## Обучаемый классификатор

Сеть получает 9 признаков окна: максимум и 99-й процентиль скорости, максимум абсолютной вертикальной скорости, число возвратных выбросов, число чередующихся поворотов, максимальную длину серии чередований, долю резких поворотов, долю расхождений скоростей и 99-й процентиль пространственной невязки. Преобразование log(1+x), среднее и масштаб определены по обучающей выборке. Архитектура: 9→48→24→1, ReLU, dropout 0,15, sigmoid при предсказании. Оптимизатор AdamW, шаг 0,001, размер батча 512. Обучение остановлено после {metrics['epochs']} эпох по валидационной функции потерь с сохранением лучшего состояния.

На объект используется до 24 равномерно расположенных окон. Сначала вес каждого окна делится на число окон с тем же `id`. Затем веса нормируются отдельно внутри каждого класса, чтобы уравнять вклад классов. Метки окон наследуются от метки объекта: это слабая разметка, поскольку не каждая точка ошибочного фрагмента обязана быть дефектной. Итоговая оценка объекта — 90-й процентиль оценок окон. Такой способ может пропустить короткий дефект между выбранными окнами; физические правила дополнительно проверяют весь трек.

Разделение выполнено по `id` до обучения: {metrics['n_train_groups']} групп для обучения, {metrics['n_validation_groups']} для валидации и {metrics['n_test_groups']} для теста. Идентификаторы групп сохранены в `split.json`, пересечение проверено программно. Порог {metrics['threshold']:.2f} выбран по balanced accuracy гибридного решения только на валидации. На тесте порог не менялся. Seed = {metrics['seed']}. Обучение и нейросетевые предсказания выполнены в Google Colab на {metrics['device']}, PyTorch {metrics['torch_version']}; чтение JSON и геометрические признаки рассчитаны CPU той же облачной сессии.

## Результаты оценки

Положительный класс — некорректный трек. Строки матрицы соответствуют эталону, столбцы предсказанию. Общий размер теста {int(cm.sum())} объектов. Это тест на предоставленной разметке после исключения слишком коротких фрагментов; он не оценивает качество на всех новых датах.

![Матрицы на одном тестовом наборе](confusion_comparison.png)

Гибридный алгоритм нашёл {cm[1,1]} из {int(cm[1].sum())} ошибочных объектов и пропустил {cm[1,0]}. На корректных примерах он дал {cm[0,1]} ложных тревог из {int(cm[0].sum())}. Полнота обнаружения ошибок составила {r['incorrect']['recall']:.1%}, точность метки «некорректный» (precision) — {r['incorrect']['precision']:.1%}, F1 — {r['incorrect']['f1-score']:.3f}. Общая доля верных решений составила {r['accuracy']:.1%}, сбалансированная точность — {metrics['balanced_accuracy']:.1%}.

Одни физические правила на том же тесте нашли {rules_cm[1,1]} ошибочных объектов и дали {rules_cm[0,1]} ложных тревог. Сеть помогла обнаружить ещё {cm[1,1]-rules_cm[1,1]} дефектных объектов, при этом число ложных тревог выросло на {cm[0,1]-rules_cm[0,1]}. 95%-й интервал Уилсона для полноты гибридного метода составляет {recall_interval[0]:.1%}–{recall_interval[1]:.1%} при допущении независимости тестовых объектов.

Сырые файлы не имеют эталонной разметки. На карте потока показаны примеры предсказаний, а матрица оценивает качество на предоставленных размеченных данных. Для количественной оценки качества на новых датах нужна независимая разметка.

## Обработка потока и выходные файлы

В {len(manifest['files'])} файлах алгоритм отнёс {counts.get('correct',0)} треков к корректным и {counts.get('incorrect',0)} к некорректным. Предварительный отбор исключил {counts.get('rejected',0)} треков. Подробные числа по датам находятся в `file_counts.csv`. `correct.json` и `incorrect.json` содержат исходные записи точек, отсортированные по времени внутри рейса, без добавления признаков модели. Категории треков и основания решения находятся в `track_summary.csv`. `rejected.json` сохраняет записи, не прошедшие предварительный отбор. На карте представлены первые восемь доступных примеров каждого класса. [Карта обработанного потока]({production_map})

Эти категории являются результатом алгоритма. В частности, число записей в `correct.json` не означает число безошибочных полётов. Для разбора тестовых ошибок сохранён `test_predictions.csv`; для продолжения эксперимента — веса сети, параметры нормализации, разделение выборок и версии библиотек.

## Выводы

Реализован воспроизводимый конвейер: загрузка двух форматов JSON, отбор треков, расчёт признаков движения, бинарная классификация и экспорт. Физические критерии объясняют часть решений, а обучаемая модель проверяет сочетания локальных признаков. По тестовой матрице видны как пропуски дефектов, так и ложные тревоги; полученную оценку нельзя переносить на неразмеченные даты без проверки. Следующий проверяемый шаг — независимая разметка случайной выборки новых рейсов, включая сложные реальные манёвры и отдельную категорию спорных случаев.

## Источники

- Предоставленные JSON, презентация и пояснения к слайдам. Материалы задания
- Junzi Sun. The 1090 Megahertz Riddle: [позиция и высота ADS-B](https://mode-s.org/1090mhz/content/ads-b/3-airborne-position.html), [скорость](https://mode-s.org/1090mhz/content/ads-b/5-airborne-velocity.html). Тип высоты и точность зависят от сообщения; JSON не содержит всех первичных признаков качества.
- [Документация scikit-learn о разделении выборок](https://scikit-learn.org/stable/modules/cross_validation.html).
- Kassis T., Agarwal V., He Y., Patel D., Brueckner A. M. (2026). [Scientific Agent Skills: A Library of Procedural Knowledge for Research Agents](https://doi.org/10.48550/arXiv.2609.00065). Использованы процедурные рекомендации анализа и визуализации.
'''
    (rep/'report.md').write_text(report)
    # Markdown is converted in Colab; all raster figures are embedded in the HTML.
    import markdown
    body=markdown.markdown(report,extensions=['fenced_code','tables'])
    for name in ['cases.png','algorithm.png','confusion_comparison.png']:
        b64=base64.b64encode((rep/name).read_bytes()).decode();body=body.replace(f'src="{name}"',f'src="data:image/png;base64,{b64}"')
    (rep/'report.html').write_text('<!doctype html><html lang="ru"><meta charset="utf-8"><title>Классификация траекторий</title><style>body{font:17px/1.6 system-ui;max-width:1000px;margin:40px auto;padding:24px;color:#172334}img{max-width:100%}pre{overflow:auto;background:#f2f5f8;padding:16px}a{color:#075985}</style>'+body+'</html>')
    print('Отчёт:',rep/'report.html');print('Примеры:',detail);return cases

if __name__=='__main__':run()
