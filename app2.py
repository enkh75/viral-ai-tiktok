from pathlib import Path
import re
import warnings
import joblib
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title='VIRAL AI | Analytics', page_icon='⚡', layout='wide')
# Theme follows Streamlit's native System / Light / Dark preference.
# No fixed background or text colors: all native widgets follow the active theme.
from html import escape
import io
PANEL='none'; INK='#202020'; MUTED='#515151'; PURPLE='#9271e8'; CYAN='#159ca9'; PINK='#d64b91'
st.markdown("""<style>
:root {--va-purple:#8051ef;--va-cyan:#12bce9;--va-pink:#e94fa7;}
.stApp {background:radial-gradient(ellipse at 96% 0%,rgba(45,180,247,.13),transparent 35%),radial-gradient(ellipse at 8% 35%,rgba(141,76,250,.15),transparent 40%),var(--background-color);}
[data-testid="stHeader"] {background:transparent;}
.block-container {max-width:1480px;padding-top:3.2rem;padding-bottom:3rem;}
[data-testid="stSidebar"] {background:linear-gradient(160deg,rgba(139,92,246,.10),rgba(18,188,233,.05)),var(--secondary-background-color);border-right:1px solid rgba(139,92,246,.22);}
h1,h2,h3 {letter-spacing:-.035em;} h2{font-size:1.5rem!important;}
.hero,.research-card,.scorecard,.va-card {border:1px solid rgba(139,92,246,.28);border-radius:20px;padding:24px;margin-bottom:16px;background:linear-gradient(125deg,rgba(139,92,246,.11),rgba(14,165,233,.055)),var(--background-color);box-shadow:0 8px 28px rgba(95,58,190,.09);}
.hero {position:relative;overflow:hidden;padding:30px 34px;}
.hero:after{content:"";position:absolute;right:-45px;top:-95px;width:250px;height:250px;border:35px solid rgba(126,82,239,.12);border-radius:50%;box-shadow:0 0 55px rgba(18,188,233,.20);pointer-events:none;}
.hero h1 {font-size:clamp(27px,3.5vw,45px);line-height:1.15;margin:12px 0;position:relative;z-index:1;}
.hero p {line-height:1.55;max-width:950px;position:relative;z-index:1;}
.kicker {font-size:11px;font-weight:800;letter-spacing:.15em;color:#8051ef;}
.brand {font-size:28px;font-weight:800;letter-spacing:-.04em;display:flex;align-items:center;gap:12px;}
.brand-icon {display:inline-grid;place-items:center;background:linear-gradient(145deg,#22c7fa,#7b36e9 70%,#b456f4);color:white;border-radius:14px;width:44px;height:44px;box-shadow:0 6px 22px #8051ef55;}
.brand small {display:block;font-size:10px;letter-spacing:.08em;opacity:.75;font-weight:500;}
.note {border-left:3px solid #9271e8;background:rgba(139,92,246,.09);padding:14px 18px;border-radius:8px;margin:10px 0;}
[data-testid="stMetric"] {border:1px solid rgba(139,92,246,.23);background:linear-gradient(145deg,rgba(139,92,246,.09),rgba(18,188,233,.04)),var(--background-color);border-radius:18px;padding:17px;box-shadow:0 6px 22px rgba(95,58,190,.07);}
[data-testid="stMetricLabel"] p {white-space:normal;overflow-wrap:anywhere;} [data-testid="stMetricValue"]{font-weight:750;letter-spacing:-.04em;}
[data-testid="stSidebar"] [role="radiogroup"] label {padding:11px 12px;border-radius:12px;width:100%;margin-bottom:3px;}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {background:linear-gradient(100deg,rgba(139,92,246,.24),rgba(18,188,233,.10));outline:1px solid rgba(139,92,246,.45);}
.stButton button,.stFormSubmitButton button {background:linear-gradient(105deg,#7839eb,#5264ed,#098ecf);color:white!important;border:none;border-radius:12px;font-weight:700;min-height:44px;box-shadow:0 5px 18px rgba(105,64,199,.22);}
[data-testid="stForm"], [data-testid="stVerticalBlockBorderWrapper"] {border-radius:18px;}
.scorecard{text-align:center;}.adaptive-chart {border:1px solid rgba(139,92,246,.18);border-radius:18px;background:linear-gradient(140deg,rgba(139,92,246,.06),rgba(18,188,233,.035));padding:10px;}.adaptive-chart svg {display:block;width:100%;height:auto;max-height:520px;}
@media(max-width:640px){.block-container{padding-left:1rem;padding-right:1rem}.hero,.research-card,.va-card{padding:16px}}
</style>""",unsafe_allow_html=True)

@st.cache_resource
def load_model():
    return joblib.load(ROOT / 'tiktok_viral_model.pkl')

@st.cache_data
def table(name):
    return pd.read_csv(ROOT / name)

bundle=load_model(); model=bundle['model']; threshold=float(bundle['threshold'])
comparison=table('model_comparison.csv'); test=table('test_results.csv'); importance=table('feature_importance.csv')
metrics=['Accuracy','Precision','Recall','F1-score','ROC-AUC','AP']
labels={'duration_sec':'Бейне ұзақтығы','language':'Тіл','caption_length':'Мәтін ұзындығы','word_count':'Сөздер саны','hashtag_count':'Хэштегтер','day_of_week':'Апта күні','mention_count':'Аталымдар','country':'Ел','is_weekend':'Демалыс күні','post_hour':'Жариялау сағаты'}

def hero(tag,title,description):
    st.markdown(f'<div class="hero"><div class="kicker">{tag}</div><h1>{title}</h1><p>{description}</p></div>',unsafe_allow_html=True)

def chart_axes(figsize=(8,4)):
    fig,ax=plt.subplots(figsize=figsize,facecolor=PANEL)
    ax.set_facecolor(PANEL); ax.tick_params(colors=MUTED,labelsize=9)
    for spine in ax.spines.values(): spine.set_visible(False)
    ax.grid(axis='y',color='#52516e',alpha=.25); ax.set_axisbelow(True)
    ax.xaxis.label.set_color(MUTED); ax.yaxis.label.set_color(MUTED)
    return fig,ax

def show(fig):
    fig.tight_layout(pad=1.5)
    # SVG text inherits the browser's active theme immediately.
    buf=io.StringIO()
    with plt.rc_context({'svg.fonttype':'none'}):
        fig.savefig(buf,format='svg',transparent=True)
    plt.close(fig)
    svg=buf.getvalue(); svg=svg[svg.index('<svg'):]
    svg=re.sub(r'(?i)fill: (#202020|#515151|#000000)(?=[;" ])','fill: currentColor',svg)
    svg=re.sub(r'(?i)stroke: (#202020|#515151|#000000)(?=[;" ])','stroke: currentColor',svg)
    st.markdown('<div class="adaptive-chart">'+svg+'</div>',unsafe_allow_html=True)

def ap_chart():
    d=comparison.sort_values('AP'); fig,ax=chart_axes((7,3.4))
    bars=ax.barh(d['Model'],d['AP'],color=[CYAN if n==bundle['model_name'] else PURPLE for n in d['Model']],height=.55)
    ax.bar_label(bars,fmt='%.4f',padding=5,color=INK,fontsize=9); ax.set_xlim(0,max(d.AP)*1.28); ax.set_xlabel('Average Precision'); ax.grid(False); show(fig)

def feature_chart():
    d=importance.sort_values('Importance'); fig,ax=chart_axes((8,4.6))
    ax.barh(d.Feature.map(labels).fillna(d.Feature),d.Importance,color=[CYAN if x>=0 else PINK for x in d.Importance],height=.64)
    ax.axvline(0,color=MUTED,lw=.8); ax.set_xlabel('AP өзгерісі'); ax.grid(False); show(fig)

def score_gauge(score):
    fig,ax=plt.subplots(figsize=(5,2.6),subplot_kw={'polar':True},facecolor=PANEL)
    ax.set_facecolor(PANEL); ax.set_theta_direction(-1); ax.set_theta_offset(np.pi); ax.set_ylim(0,1); ax.set_axis_off()
    ax.bar(np.pi/2,.23,width=np.pi,bottom=.72,color='#35364e',align='center')
    if score>0: ax.bar(np.pi*score/2,.23,width=np.pi*score,bottom=.72,color=PURPLE,align='center')
    ax.plot([np.pi*threshold,np.pi*threshold],[.66,1],color=CYAN,lw=3)
    ax.text(.5,.48,f'{score:.4f}',transform=ax.transAxes,ha='center',va='center',color=INK,fontsize=26,fontweight='bold')
    ax.text(.5,.35,'MODEL SCORE',transform=ax.transAxes,ha='center',color=MUTED,fontsize=9)
    show(fig)

st.sidebar.markdown('<div class="brand"><span class="brand-icon">▶</span><span>ViralAI<small>Predict · Research · Learn</small></span></div>',unsafe_allow_html=True)
st.sidebar.divider()
pages=['Басты бет','Болжам жасау','Датасет','Деректерді талдау','ML әдістемесі','Эксперименттер','Модельдерді салыстыру','Модель нәтижелері','Метрикалар','Жоба туралы']
page=st.sidebar.radio('Мәзір',pages,key='page')
st.sidebar.divider(); st.sidebar.caption('Тақырып / Theme: ⋮ → Settings → System / Light / Dark'); st.sidebar.caption('System — құрылғының түс режиміне автоматты бейімделеді.'); st.sidebar.caption('ML ENGINE / LightGBM'); st.sidebar.caption('2026 · Оқу жобасы'); st.sidebar.caption('V4 · Research dashboard')

if page=='Басты бет':
    hero('ҒЫЛЫМИ-ЗЕРТТЕУ ЖОБАСЫ · 2026','TikTok бейнелерінің вирусша таралуын болжау','VIRAL AI — машиналық оқыту негізінде бейненің сипаттамалары бойынша вирустық әлеуетін бағалайтын оқу веб-қосымшасы.')
    st.markdown("""<div class="research-card"><div class="kicker">ТИТУЛДЫҚ БӨЛІМ</div><h3>Орындағандар</h3><p>Даулетбек Энхара<br>Екінші студенттің толық аты-жөні (толтыру қажет)</p><p>Пән: Машиналық оқыту · 2026</p></div>""",unsafe_allow_html=True)
    a,b,c,d=st.columns(4); a.metric('Жазбалар','50 000'); b.metric('Бейнелер','46 961'); c.metric('ML + Baseline','3 + 1'); d.metric('Кіріс белгілері','10')
    l,r=st.columns([1.5,1])
    with l:
        st.subheader('Модельдер рейтингі · Validation AP'); ap_chart()
    with r:
        st.subheader('Модель сапасы · Test')
        a,b=st.columns(2); a.metric('Accuracy',f"{test.iloc[0]['Accuracy']:.2%}"); b.metric('Recall',f"{test.iloc[0]['Recall']:.2%}")
        st.caption('Accuracy жоғары болғанымен, вирустық бейнелерді анықтау сапасы төмен.')
        st.metric('Таңдалған модель',bundle['model_name'])
    def go(): st.session_state.page='Болжам жасау'
    st.button('⚡ Болжам жасау →',on_click=go,use_container_width=True)
    st.subheader('01 · Жобаның өзектілігі')
    st.markdown("""**Шешілмеген мәселе:** бейненің жарияланғанға дейін танымал болатынын нақты білу қиын. Қаралым саны кейін ғана белгілі болады.

**Кімге пайдалы?** Контент жасаушыларға, блогерлерге, SMM мамандарына және маркетологтарға.

**Не үшін қажет?** Бейне сипаттамалары негізінде вирустық әлеуетті зерттеу және қандай белгілердің болжамға пайдалы екенін бағалау. Жүйе табысқа кепілдік бермейді.""")
    st.subheader('02 · Жобаның мақсаты мен міндеттері')
    st.write('Мақсаты: TikTok бейнелерінің вирустық әлеуетін бағалайтын машиналық оқыту модельдерін әзірлеу, салыстыру және таңдалған модельді веб-қосымшаға енгізу.')
    st.markdown("""1. Деректерді жинақтау және зерттеу іріктемесін қалыптастыру.
2. Деректерді тазалау, EDA жүргізу және кіріс белгілерін дайындау.
3. Baseline және үш ML моделін оқыту, метрикалар арқылы салыстыру.
4. Үздік модельді таңдау, жіктеу шегін анықтау және тестілеу.
5. Жұмыс істейтін веб-қосымша әзірлеу.
6. Қосымша эксперименттер мен гиперпараметрлерді оңтайландыру (жоспарда).""")
    st.subheader('03 · Біздің үлесіміз')
    st.markdown("""1. Ашық дереккөзден 50 000 жазбалық зерттеу іріктемесін қалыптастырып, тазаладық.
2. 10 кіріс белгісін дайындап, мақсатты класты анықтадық.
3. Dummy Classifier, Logistic Regression, CatBoost және LightGBM модельдерін оқытып, салыстырдық; таңдалған модельді тестіледік және қателерін талдадық.
4. Streamlit веб-қосымшасын әзірлеп, GitHub және Streamlit Cloud арқылы жарияладық.
5. AI көмегін код дайындау, түсіндіру, қателерді түзету және интерфейсті әзірлеу үшін қолдандық.""")
    st.info('Вирустық бейне — бақылау сәтінде кемінде 100 000 қаралым жинаған бейне (зерттеудің шартты критерийі). Қазіргі тест Recall: 6,03%. Қосымша эксперименттер әлі орындалмаған.')
elif page=='Болжам жасау':
    hero('02 / PREDICT','Бейненің вирустық әлеуеті','10 кіріс белгісі · LightGBM · Қаралым, лайк және репост болжамға берілмейді.')
    l,r=st.columns([1.25,1])
    with l:
        st.subheader('Бейне параметрлері')
        with st.form('prediction'):
            duration=st.number_input('Бейне ұзақтығы (секунд)',min_value=0.001,value=30.0,step=1.0,format='%.3f')
            caption=st.text_area('Бейне сипаттамасы',placeholder='Мәтін және #хэштегтер',height=120)
            a,b=st.columns(2)
            country=a.text_input('Ел коды (мысалы, AE)',value='AE').strip().upper() or 'unknown'
            language=b.text_input('Тіл коды (en, ru, kk, ar, un)',value='en').strip().lower() or 'unknown'
            days=['Дүйсенбі','Сейсенбі','Сәрсенбі','Бейсенбі','Жұма','Сенбі','Жексенбі']
            day=a.selectbox('Апта күні',range(7),format_func=lambda i:days[i]); hour=b.slider('Жариялау сағаты (UTC)',0,23,18)
            submit=st.form_submit_button('⚡ Болжам жасау',use_container_width=True)
    with r:
        st.subheader('Болжам нәтижесі')
        if submit:
            row={'duration_sec':duration,'caption_length':len(caption),'word_count':len(caption.split()),'hashtag_count':len(re.findall(r'#\w+',caption)),'mention_count':len(re.findall(r'@\w+',caption)),'post_hour':hour,'day_of_week':day,'is_weekend':int(day>=5),'country':country,'language':language}
            X=pd.DataFrame([row],columns=bundle['features'])
            with warnings.catch_warnings():
                warnings.filterwarnings('ignore',message='X does not have valid feature names, but LGBMClassifier was fitted with feature names')
                score=float(model.predict_proba(X)[0,1])
            score_gauge(score); a,b=st.columns(2); a.metric('Модель бағасы (0–1)',f'{score:.4f}'); b.metric('Жіктеу шегі',f'{threshold:.4f}')
            if score>=threshold: st.success('Болжанған класс: Viral (1)')
            else: st.info('Болжанған класс: Not Viral (0)')
            if country!='AE': st.warning('Оқыту деректерінде БАӘ басым. Басқа елдер үшін сапа расталмаған.')
            with st.expander('Модельге берілген 10 белгі'): st.dataframe(X,hide_index=True)
        else:
            st.markdown('<div class="scorecard"><div class="kicker">READY TO ANALYZE</div><h2>—</h2><p>Параметрлерді енгізіп, болжам жасау батырмасын басыңыз.</p></div>',unsafe_allow_html=True)
            st.metric('Жіктеу шегі',f'{threshold:.4f}')
        st.warning('Модель бағасы калибрленбеген, нақты ықтималдық емес. Тест Recall 6,03%: көптеген вирустық бейнелер анықталмайды.')
elif page=='Датасет':
    hero('DATASET / VIRAL-50K','VIRAL-50K','TikTok 5.6B Videos ашық дереккөзінен қалыптастырылған зерттеу іріктемесі. Бұл бастапқы деректерді өзіміз жинадық дегенді білдірмейді.')
    a,b,c=st.columns(3); a.metric('Жазба','50 000'); b.metric('Бастапқы баған','31'); c.metric('Бейне','46 961')
    st.markdown('**Дереккөзі:** [Hugging Face · datasocial/tiktok-5.6B-videos](https://huggingface.co/datasets/datasocial/tiktok-5.6B-videos)')
    st.write('2025 жылғы қаңтар–мамыр айларынан streaming және буферлік араластыру арқылы әр айдан 10 000 жазба алынды. 3 039 фото алынып тасталды. Кемінде 90 күн бақыланған бейнелер модельге таңдалды. БАӘ деректері басым.')
    st.subheader('Модельге арналған деректер сөздігі')
    st.dataframe(pd.DataFrame([(k,v,'Санаттық' if k in ['country','language'] else 'Сандық') for k,v in labels.items()],columns=['Баған','Сипаттама','Түрі']),hide_index=True,use_container_width=True)
    st.write('Мақсатты айнымалы: is_viral = 1, егер бақылау сәтіндегі қаралым ≥ 100 000; әйтпесе 0. Қаралым мен реакциялар кіріс белгілері ретінде қолданылмайды.')
    dataset_path=ROOT/'viral_50k_sample.csv'
    if dataset_path.exists():
        st.dataframe(pd.read_csv(dataset_path).head(30),hide_index=True)
        st.download_button('Деректер үлгісін жүктеу',dataset_path.read_bytes(),file_name=dataset_path.name,mime='text/csv')
    else:
        st.info('Нақты іріктеме CSV файлы репозиторийге әлі қосылмаған. Жеке деректер кестесі дайын болған кезде осы бөлімде көрсетіледі.')
elif page=='ML әдістемесі':
    hero('METHOD / CLASSIFICATION','ML әдістемесі','Неліктен осы модельдер таңдалды?')
    methods=[('Dummy Classifier','Baseline: ең жиі кездесетін класты болжайды. Қалған модельдерге салыстыру негізі.'),('Logistic Regression','Қарапайым және түсіндірілетін бинарлық классификация; сызықтық байланыстарды бағалайды.'),('CatBoost','Категориялық белгілерді тікелей өңдейтін градиенттік бустинг.'),('LightGBM','Күрделі сызықтық емес тәуелділіктерді анықтайтын ағаштарға негізделген градиенттік бустинг.')]
    for i in range(0,4,2):
        for col,(name,desc) in zip(st.columns(2),methods[i:i+2]):
            with col: st.markdown(f'<div class="va-card"><h3>{name}</h3><p>{desc}</p></div>',unsafe_allow_html=True)
    st.subheader('Оқыту тәртібі'); a,b,c=st.columns(3); a.metric('Train','70%'); b.metric('Validation','15%'); c.metric('Test','15%')
    st.write('Stratify кластардың пропорциясын сақтайды. Logistic Regression және LightGBM үшін OneHotEncoder қолданылды. Класс салмақтары теңгерімсіздікті ескеруге көмектесті. CatBoost ерте тоқтату әдісімен оқытылды. Үздік модель Validation AP бойынша таңдалды.')
    st.subheader('Гиперпараметрлер'); st.code('LGBMClassifier(n_estimators=500, learning_rate=0.05, num_leaves=31, class_weight="balanced", random_state=42)',language='python')
    st.caption('Бұл бастапқы модель параметрлері. Жүйелі Hyperparameter Tuning әлі орындалмаған.')
elif page=='Эксперименттер':
    hero('RESEARCH / EXPERIMENTS','Эксперименттер және Fine-tuning','Бастапқы модельді жақсарту жоспары. Орындалмаған эксперименттерге нәтиже жазылмайды.')
    rows=[('E0','Бастапқы модельдер','Орындалды'),('E1','Random Oversampling','Жоспарда'),('E2','SMOTENC','Жоспарда'),('E3','Жаңа белгілер','Жоспарда'),('E4','TF-IDF','Жоспарда'),('E5','LightGBM Tuning','Жоспарда'),('E6','CatBoost Tuning','Жоспарда'),('E7','Logistic Regression Tuning','Жоспарда'),('E8','Random Forest / XGBoost','Жоспарда'),('E9','Әдістерді біріктіру','Жоспарда'),('E10','Жаңа тәуелсіз тест','Жоспарда')]
    st.dataframe(pd.DataFrame(rows,columns=['ID','Эксперимент','Күйі']),hide_index=True,use_container_width=True)
    st.subheader('Модельді қалай жақсартамыз?')
    st.markdown('**SMOTENC:** санаттық және сандық белгілерді ескеріп, тек Train жиынындағы сирек класс мысалдарын көбейту.  **Жаңа белгілер:** emoji_count, question_count, exclamation_count, has_caption, has_hashtag, avg_word_length, hashtag_ratio, hour_sin, hour_cos.  **TF-IDF:** мәтіндегі сөздерді сандық векторға айналдыру.  **Tuning:** параметрлер комбинацияларын кросс-валидацияда салыстыру.  **Датасетті кеңейту:** географиялық әркелкілікті арттыру.')
    st.subheader('Бастапқы нәтиже және жаңа модель'); st.dataframe(pd.DataFrame({'Метрика':metrics,'V1 — Test':[float(test.iloc[0][k]) for k in metrics],'V2':['Тексеріледі']*len(metrics)}),hide_index=True)
    st.warning('V2 нәтижелері әлі жоқ. Соңғы салыстыру үшін жаңа тәуелсіз тест жиыны қажет.')
    st.subheader('Fine-tuning / Hyperparameter Tuning'); st.write('Бұл жобада гиперпараметрлерді іздеу жүргізіледі: ағаштар саны, оқу жылдамдығы, жапырақтар саны және басқа параметрлер. Бұл алдын ала оқытылған нейрондық модельді fine-tuning жасаудан ерекшеленеді.')
elif page=='Деректерді талдау':
    hero('03 / DATA INTELLIGENCE','Деректерді талдау','2025 жылғы қаңтар–мамыр · TikTok 5.6B деректер жиыны')
    a,b,c=st.columns(3); a.metric('Бастапқы жазбалар','50 000'); b.metric('Бейнелер','46 961'); c.metric('Вирус шегі','100 000')
    l,r=st.columns([1,1.6])
    with l:
        st.subheader('Жарияланым түрлері'); fig,ax=plt.subplots(figsize=(4,3.4),facecolor=PANEL); ax.pie([46961,3039],colors=[PURPLE,CYAN],startangle=90,wedgeprops={'width':.25,'edgecolor':PANEL}); ax.text(0,0,'50 000',ha='center',va='center',color=INK,fontsize=20,fontweight='bold'); show(fig); st.caption('Бейне: 46 961 · Фото: 3 039')
        st.markdown('Дереккөз: [TikTok 5.6B](https://huggingface.co/datasets/datasocial/tiktok-5.6B-videos). Кемінде 90 күн бақыланған бейнелер таңдалды. Мақсат: бақылау сәтіндегі қаралым ≥ 100 000.')
    with r:
        st.subheader('Белгілердің маңыздылығы'); feature_chart(); st.caption('Permutation Importance · Себеп-салдар байланысын дәлелдемейді.')
    st.dataframe(importance.round(4),hide_index=True)
elif page=='Модельдерді салыстыру':
    hero('04 / MODEL LAB','Модельдерді салыстыру','Валидация жиынында төрт тәсілдің нәтижесін салыстыру.')
    a,b,c=st.columns(3); a.metric('AP көшбасшысы','LightGBM'); b.metric('ROC-AUC көшбасшысы','CatBoost'); c.metric('Негізгі метрика','AP')
    l,r=st.columns(2)
    with l: st.subheader('Average Precision'); ap_chart()
    with r:
        st.subheader('Recall және ROC-AUC'); fig,ax=chart_axes((7,3.4)); d=comparison; y=np.arange(len(d)); ax.barh(y-.17,d.Recall,height=.3,color=PINK,label='Recall'); ax.barh(y+.17,d['ROC-AUC'],height=.3,color=CYAN,label='ROC-AUC'); ax.set_yticks(y,d.Model); ax.invert_yaxis(); ax.set_xlim(0,1); ax.legend(facecolor='none',labelcolor=INK,edgecolor='none'); show(fig)
    st.dataframe(comparison.round(4),hide_index=True)
    st.caption('LightGBM AP бойынша үздік; CatBoost ROC-AUC және Recall бойынша үздік.')
    with st.expander('Жіктеу шегін оңтайландыру'): st.image(str(ROOT/'threshold_optimization.png'))
elif page=='Модель нәтижелері':
    hero('05 / EVALUATION','Тест нәтижелері','Тәуелсіз тест жиыны · LightGBM · Оңтайландырылған жіктеу шегі')
    for start in (0,3):
        cols=st.columns(3)
        for col,key in zip(cols,metrics[start:start+3]): col.metric(key,f'{test.iloc[0][key]:.4f}')
    l,r=st.columns([1.25,1])
    with l:
        st.subheader('Қателер матрицасы'); fig,ax=chart_axes((5,4)); cm=np.array([[6830,80],[109,7]]); ax.imshow(np.log1p(cm),cmap='Purples'); ax.set_xticks([0,1],['Not Viral','Viral']); ax.set_yticks([0,1],['Not Viral','Viral']); ax.set_xlabel('Болжанған класс'); ax.set_ylabel('Нақты класс'); ax.grid(False)
        for i in range(2):
            for j in range(2): ax.text(j,i,f'{cm[i,j]:,}',ha='center',va='center',fontsize=17,fontweight='bold',color='white' if cm[i,j]>1000 else '#201535')
        show(fig); st.caption('Түс шкаласы: log(1 + count). Ұяшықтарда нақты сандар.')
    with r:
        st.subheader('Сирек класты анықтау'); st.metric('Анықталған вирус бейнелер','7 / 116'); st.metric('Өткізіп алған бейнелер','109'); st.warning('Жоғары Accuracy сирек класты жақсы анықтайды деген сөз емес.')
elif page=='Метрикалар':
    hero('EVALUATION / FORMULAS','Метрикалар қалай есептеледі?','LightGBM бастапқы моделінің нақты тест нәтижесі. TP=7, TN=6830, FP=80, FN=109.')
    entries=[('Accuracy',r'\frac{TP+TN}{TP+TN+FP+FN}', '(7 + 6830) / 7026 = 97,31%'),('Precision',r'\frac{TP}{TP+FP}', '7 / 87 = 8,05%'),('Recall',r'\frac{TP}{TP+FN}', '7 / 116 = 6,03%'),('F1-score',r'\frac{2PR}{P+R}', '14 / 203 = 0,0690'),('ROC-AUC',r'\int_0^1 TPR(FPR)\,dFPR','0,6119 · барлық модель бағалары бойынша'),('Average Precision',r'\sum_n (R_n-R_{n-1})P_n','0,0359 · барлық модель бағалары бойынша')]
    for i in range(0,len(entries),2):
        for col,(name,formula,desc) in zip(st.columns(2),entries[i:i+2]):
            with col:
                with st.container(border=True): st.subheader(name); st.latex(formula); st.write(desc)
    st.caption('TP — дұрыс вирустық болжам; TN — дұрыс қарапайым болжам; FP — жалған оң; FN — жалған теріс. P — Precision, R — Recall. ROC-AUC және AP бір ғана қателер матрицасынан есептелмейді.')
else:
    hero('06 / PROJECT' ,'Жоба туралы','TikTok бейнелерінің вирустық әлеуетін метадеректер негізінде бағалау және үш ML алгоритмін салыстыру.')
    a,b,c=st.columns(3); a.metric('Train','70%'); b.metric('Validation','15%'); c.metric('Test','15%')
    st.write('Стратификацияланған кездейсоқ бөлу. Модель мен жіктеу шегі валидация нәтижесі бойынша таңдалды.')
    st.subheader('Шектеулер'); st.markdown('''- Кластардың теңгерімсіздігі.
- Географиялық іріктеу: БАӘ басым, шектеулі буферлік араластыру.
- Бейненің визуалды және дыбыстық мазмұны зерттелмеген.
- Бақылау мерзімі бірдей емес; нақты 90 күндік болжам емес.
- Кездейсоқ бөлу болашақ трендтердегі сапаны растамайды.
- Модель бағасы калибрленбеген, оқу прототипі.''')
    st.subheader('Технологиялар'); st.write('Python · pandas · scikit-learn · CatBoost · LightGBM · Streamlit · Matplotlib')
    st.markdown('[GitHub репозиторийі](https://github.com/enkh75/viral-ai-tiktok)')

    st.subheader('Қорытынды · орындалған міндеттер')
    st.markdown("""1. 50 000 жазбалық зерттеу іріктемесі қалыптастырылды.
2. Деректер тазаланып, EDA және 10 кіріс белгісі дайындалды.
3. Үш ML алгоритмі мен Baseline салыстырылды.
4. LightGBM таңдалып, тестіленді; сирек класты анықтау шектеуі анықталды.
5. Веб-қосымша әзірленіп, интернетке жарияланды.
6. Жаңа эксперименттер және гиперпараметрлерді оңтайландыру әлі орындалмаған.""")
