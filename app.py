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
DARK='#101125'; PANEL='#17182f'; INK='#f2efff'; MUTED='#a6a8c8'; PURPLE='#a78bfa'; CYAN='#46e5ee'; PINK='#f472b6'
st.markdown('''<style>
.stApp {background:radial-gradient(ellipse at 80% 0%,#24204c 0%,transparent 45%),radial-gradient(ellipse at 0% 80%,#28153d 0%,transparent 45%),#0b0c1b;color:#f2efff;}
[data-testid="stHeader"] {background:transparent;}
[data-testid="stSidebar"] {background:linear-gradient(160deg,#1a1933,#101125);border-right:1px solid #51417a;}
[data-testid="stSidebar"] label {color:#d9d5f6!important;}
[data-testid="stSidebar"] [role="radiogroup"] {gap:8px;}
[data-testid="stSidebar"] [role="radiogroup"] label {padding:12px;border-radius:12px;background:#ffffff07;border:1px solid #ffffff08;}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {background:linear-gradient(100deg,#7147c966,#3c70c544);border-color:#9b7cf9;box-shadow:0 0 18px #a78bfa22;}
.block-container {max-width:1440px;padding-top:2.4rem;padding-bottom:3rem;}
h1,h2,h3 {color:#f5f1ff!important;letter-spacing:-.035em;}
[data-testid="stMetric"] {background:linear-gradient(140deg,#252044,#151b33);border:1px solid #65518b;border-radius:18px;padding:18px;box-shadow:0 4px 24px #4b2d8026;}
[data-testid="stMetricValue"] {color:#c4b5fd!important;}
[data-testid="stMetricLabel"] {color:#bfc1df!important;}
[data-testid="stVerticalBlockBorderWrapper"], [data-testid="stForm"] {background:#17182fbb;border:1px solid #4b426b;border-radius:18px;}
.stButton button,.stFormSubmitButton button {background:linear-gradient(110deg,#7045e8,#b337d2);border:1px solid #c5a3ff;color:#fff!important;border-radius:12px;min-height:46px;font-weight:700;box-shadow:0 0 22px #a855f744;}
.stButton button:hover,.stFormSubmitButton button:hover {filter:brightness(1.17);border-color:#55e6ff;}
[data-baseweb="input"], [data-baseweb="textarea"], [data-baseweb="select"]>div {background:#15162b!important;border-color:#535078!important;border-radius:10px;}
.hero {background:linear-gradient(120deg,#291d50,#14263e);border:1px solid #8865da;border-radius:24px;padding:30px;box-shadow:0 0 35px #914cff22;margin-bottom:22px;}
.kicker {color:#61e6ef;font-size:12px;font-weight:700;letter-spacing:.17em;text-transform:uppercase;}
.hero h1 {font-size:clamp(30px,5vw,56px);margin:10px 0 5px;line-height:1.08;}
.hero p {color:#c2c3de;max-width:850px;margin:10px 0 0;line-height:1.6;}
.brand {font-size:25px;font-weight:800;color:#e3d6ff;letter-spacing:.06em;}
.brand small {display:block;font-size:10px;letter-spacing:.18em;color:#55e4ef;margin-top:5px;}
.note {border-left:3px solid #a78bfa;background:#211d3b;padding:14px 18px;border-radius:8px;margin:10px 0;color:#dad5ef;}
.scorecard {background:linear-gradient(155deg,#272044,#111a30);padding:20px;border-radius:20px;border:1px solid #6e58a8;text-align:center;}
@media(max-width:640px){.block-container{padding-left:1rem;padding-right:1rem}.hero{padding:20px}.hero h1{font-size:32px}}
</style>''',unsafe_allow_html=True)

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
    fig.tight_layout(pad=1.5); st.pyplot(fig); plt.close(fig)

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

st.sidebar.markdown('<div class="brand">⚡ VIRAL AI<small>INTELLIGENT ANALYTICS</small></div>',unsafe_allow_html=True)
st.sidebar.divider()
pages=['Басты бет','Болжам жасау','Деректерді талдау','Модельдерді салыстыру','Модель нәтижелері','Жоба туралы']
page=st.sidebar.radio('Мәзір',pages,key='page')
st.sidebar.divider(); st.sidebar.caption('ML ENGINE / LightGBM'); st.sidebar.caption('2026 · Оқу жобасы')

if page=='Басты бет':
    hero('01 / OVERVIEW · MACHINE LEARNING','VIRAL AI','TikTok бейнелерінің вирусша таралуын болжау · Метадеректер негізіндегі машиналық оқыту прототипі.')
    a,b,c,d=st.columns(4); a.metric('Бастапқы жарияланымдар','50 000'); b.metric('Бейне жазбалары','46 961'); c.metric('ML алгоритмдері','3 + 1'); d.metric('Кіріс белгілері','10')
    l,r=st.columns([1.6,1])
    with l:
        st.subheader('Модельдер рейтингі'); ap_chart(); st.caption('Валидация жиыны · AP бойынша салыстыру')
    with r:
        st.subheader('ML қозғалтқышы'); st.metric('Таңдалған модель',bundle['model_name']); st.metric('Валидация AP',f'{comparison.iloc[0].AP:.4f}'); st.metric('Тест Recall',f'{test.iloc[0].Recall:.2%}')
    st.subheader('Жүйе архитектурасы'); st.markdown('<div class="note">Деректер → тазалау → белгілер құру → оқыту → бағалау → болжам</div>',unsafe_allow_html=True)
    st.info('Оқу прототипі. Модель нақты танымалдыққа кепілдік бермейді.')
    def go(): st.session_state.page='Болжам жасау'
    st.button('Болжам жасау →',on_click=go,use_container_width=True)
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
        st.subheader('Recall және ROC-AUC'); fig,ax=chart_axes((7,3.4)); d=comparison; y=np.arange(len(d)); ax.barh(y-.17,d.Recall,height=.3,color=PINK,label='Recall'); ax.barh(y+.17,d['ROC-AUC'],height=.3,color=CYAN,label='ROC-AUC'); ax.set_yticks(y,d.Model); ax.invert_yaxis(); ax.set_xlim(0,1); ax.legend(facecolor=PANEL,labelcolor=INK,edgecolor='none'); show(fig)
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
else:
    hero('06 / PROJECT','Жоба туралы','TikTok бейнелерінің вирустық әлеуетін метадеректер негізінде бағалау және үш ML алгоритмін салыстыру.')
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
