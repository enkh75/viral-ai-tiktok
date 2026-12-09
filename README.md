# VIRAL AI — TikTok бейнелерінің вирусша таралуын болжау

**Орындағандар** · Даулетбек Энхара және Дәуренқызы Ақбота

Оқу жобасы: жарияланым метадеректерінен вирустық әлеуетті бағалау. Дереккөз: https://huggingface.co/datasets/datasocial/tiktok-5.6B-videos. 2025 қаңтар–мамыр, 50 000 бастапқы жазба. Мақсат: бақылау кезінде кемінде 100 000 қаралым, бақылау ұзақтығы кемінде 90 күн.

## Іске қосу

Қолданба Python 3.13.18 ортасында тексерілді. Тәуелділіктердің нұсқалары `requirements.txt` файлында бекітілген.

```bash
python3 -m pip install -r requirements.txt
python3 -m streamlit run app.py
```

GitHub-қа осы каталогтың файлдарын және Colab .ipynb блокнотын қосыңыз. Streamlit Community Cloud арқылы app.py файлын іске қосуға болады. pkl файлын тек сенімді дереккөзден жүктеңіз.

## Нәтижелер
LightGBM validation AP 0.0732, test AP 0.0359, test ROC-AUC 0.6119, F1 0.0690, Recall 0.0603. Толық нәтижелер CSV және PNG файлдарында.

## Шектеулер
Класс теңгерімсіздігі, БАӘ басым іріктеу, бақылау ұзақтығының өзгеруі, бейненің мазмұны зерттелмеуі және калибрленбеген модель бағасы. Нақты вирустық табысқа кепілдік берілмейді.

## Зерттеу тармағы

- [Қорғауға арналған Google Colab блокноты · E0–E10](VIRAL_AI_E0_E10_Colab.ipynb)
- [Техникалық тапсырма және өзгерістер журналы](MASTER_DOCUMENT.md)
- [E0–E10 зерттеу журналы](research/ЖУРНАЛ.md)
- [Қорғауға арналған құрылым](research/ҚОРҒАУ.md)

Қолданбаны репозиторий түбірінен іске қосыңыз. Жоғарғы мәзірдегі **Theme** тармағы
System (әдепкі), Light және Dark режимдерін ауыстырады. Болжамда бұрыннан
сақталған `tiktok_viral_model.pkl` пайдаланылады.

### Зерттеуді қайта орындау

Тексерілген орта — Python 3.13.18. macOS жүйесінде LightGBM мен XGBoost үшін
OpenMP runtime (`libomp`) керек. Жүктеу скрипті Hugging Face файлдарының қажетті
бөліктерін HTTP Range арқылы оқиды. Жүктеуге кететін уақыт байланыс жылдамдығына
тәуелді. Нәтижелер `research_run/` бумасына жазылады.

```bash
python -m pip install -r research/requirements.txt
python -m research.acquire legacy
python -m research.train
python -m research.acquire holdout
python -m research.acquire expansion
python -m research.evaluate describe
python -m research.evaluate evaluate
python -m research.publish
```

`research_data/` бумасында іріктемелер мен ревизия/бақылау сомалары жазылған
манифестер бар. Оқыту E10 деректерін оқымайды. `locked_selection.json` екі модельдің
хэштері мен валидацияда таңдалған кандидат шегін бекітеді. E10 бағалауында сәйкестік
тексеріледі. Толық қайта оқыту үшін жаңа `--output` бумасын қолданыңыз. Офлайн
графиктер мен тексерілген метрикалар `research/results/` бумасында беріледі.

### Тексеру

```bash
python -m pip install pytest playwright
python -m pytest -q
PYTHONPATH=. python tests/browser_dashboard.py --port 8501 --chrome "/path/to/chrome"
```

### VIRAL-160K · E11

[Қорғауға арналған Google Colab блокноты · E0–E11](VIRAL_AI_E0_E11_Colab.ipynb)

[Барлық Python және веб-қосымша коды · Google Colab](VIRAL_AI_Full_Code_Colab.ipynb)

VIRAL-50K және 110 000 қосымша жарияланым біріктірілді. 160 000 жарияланымнан
139 469 жарамды бейне қалды. Жеті нұсқа 97 627 бейнемен оқытылып, 20 921 бейнемен
валидацияланды. [VIRAL-160K әдісі және E11 нәтижелері](research/VIRAL-160K.md)

```bash
python -m research.acquire legacy
python -m research.acquire expansion
python -m research.acquire holdout
python -m research.scale train
python -m research.acquire scale-holdout
python -m research.scale evaluate
python -m research.scale_report
```

E10 деректері E11-де бейне ID қиылысын тексеру үшін оқылады. Модельді
таңдау E11 тесті есептелгенге дейін Validation AP арқылы бекітіледі.

### E12 · XGBoost және сақтық шегі

Сайттың болжам бетінде бастапқы LightGBM және екі жіктеу шегі бар XGBoost
зерттеу режимі қатар қолжетімді. XGBoost үшін Python 3.12 немесе жаңарақ
нұсқа қажет. [E12 нәтижелері мен қайталау хаттамасы](research/E12.md)

```bash
python -m research.refine calibrate
python -m research.acquire refined-holdout
python -m research.refine evaluate
python -m research.refine publish
```

### E13 · Табылған Viral және жалған дабыл

Төрт кандидат қосымша бейнелермен оқытылып, XGBoost-тың екі жұмыс шегімен
бірдей тәуелсіз тестте салыстырылды. [Нәтижелер және қайталау нұсқаулығы](research/E13.md)

### E14 · Топтық тексеру

Бір топтағы ең жоғары ұпайлы бейнелерді тексеруге ұсынатын квота E12
және E13-тен бөлек деректе бағаланды. [E14 нәтижелері мен әдісі](research/E14.md)
