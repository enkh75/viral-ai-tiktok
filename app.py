from pathlib import Path
import re
import warnings
import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title='VIRAL AI', page_icon='🎬', layout='wide')
st.markdown('''<style>
[data-testid="stAppViewContainer"] {background:#101014;color:#f4f4f5;}
[data-testid="stSidebar"] {background:#19191f;}
h1,h2,h3 {color:#25f4ee;}
.stButton button {background:#fe2c55;color:white;border:0;}
</style>''', unsafe_allow_html=True)

@st.cache_resource
def load_model():
    return joblib.load(ROOT / 'tiktok_viral_model.pkl')

@st.cache_data
def table(name):
    return pd.read_csv(ROOT / name)

bundle = load_model()
model = bundle['model']
threshold = bundle['threshold']
comparison = table('model_comparison.csv')
test = table('test_results.csv')
importance = table('feature_importance.csv')

st.sidebar.title('VIRAL AI')
page = st.sidebar.radio('Мәзір', ['Басты бет','Болжам жасау','Деректерді талдау','Модельдерді салыстыру','Модель нәтижелері','Жоба туралы'])
st.sidebar.caption('TikTok · Machine Learning · оқу жобасы')

if page == 'Басты бет':
    st.title('VIRAL AI')
    st.subheader('TikTok бейнелерінің вирусша таралуын болжау')
    st.write('Бейне жарияланар алдында қолжетімді сипаттамалар арқылы вирустық әлеуетті бағалайтын машиналық оқыту прототипі.')
    a,b,c=st.columns(3)
    a.metric('Бастапқы жарияланымдар','50 000')
    b.metric('ML алгоритмдері','3 + Baseline')
    c.metric('Кіріс белгілері','10')
    st.info('Ең үздік модель: LightGBM (валидациядағы AP бойынша). Бұл жүйе нақты танымалдыққа кепілдік бермейді.')
    st.write('Деректер → тазалау → белгілер құру → модельдерді оқыту → бағалау → болжам')
elif page == 'Болжам жасау':
    st.title('Бейненің вирустық әлеуеті')
    st.caption('Болжам үшін қаралымдар, лайктар және репосттар қолданылмайды.')
    with st.form('prediction'):
        duration=st.number_input('Бейне ұзақтығы (секунд)', min_value=0.001, value=30.0, step=1.0, format='%.3f')
        caption=st.text_area('Бейне сипаттамасы', placeholder='Мәтін және #хэштегтер')
        a,b=st.columns(2)
        country=a.text_input('Ел коды (мысалы, AE)', value='AE').strip().upper() or 'unknown'
        language=b.text_input('Тіл коды (en, ru, kk, ar, un)', value='en').strip().lower() or 'unknown'
        days=['Дүйсенбі','Сейсенбі','Сәрсенбі','Бейсенбі','Жұма','Сенбі','Жексенбі']
        day=a.selectbox('Апта күні', range(7), format_func=lambda i:days[i])
        hour=b.slider('Жариялау сағаты (UTC)', 0,23,18)
        submit=st.form_submit_button('Болжам жасау', use_container_width=True)
    if submit:
        row={'duration_sec':duration,'caption_length':len(caption),'word_count':len(caption.split()),'hashtag_count':len(re.findall(r'#\w+',caption)),'mention_count':len(re.findall(r'@\w+',caption)),'post_hour':hour,'day_of_week':day,'is_weekend':int(day>=5),'country':country,'language':language}
        X=pd.DataFrame([row],columns=bundle['features'])
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore',message='X does not have valid feature names, but LGBMClassifier was fitted with feature names')
            score=float(model.predict_proba(X)[0,1])
        a,b=st.columns(2)
        a.metric('Модель бағасы (0–1)',f'{score:.4f}')
        b.metric('Жіктеу шегі',f'{threshold:.4f}')
        st.progress(min(1.,max(0.,score)))
        if score>=threshold:
            st.success('Болжанған класс: Viral (1)')
        else:
            st.info('Болжанған класс: Not Viral (0)')
        st.warning('Бұл калибрленбеген модель бағасы, нақты ықтималдық емес. Тест жиынында Recall 6,03%, сондықтан модель көптеген вирустық бейнелерді өткізіп алады.')
        if country!='AE': st.warning('Оқыту деректерінде AE (БАӘ) басым. Басқа елдер үшін сапа расталмаған.')
        with st.expander('Модельге берілген 10 белгі'):
            st.dataframe(X,hide_index=True)
elif page == 'Деректерді талдау':
    st.title('Деректерді талдау')
    st.write('Дереккөз: [TikTok 5.6B](https://huggingface.co/datasets/datasocial/tiktok-5.6B-videos). 2025 жылғы қаңтар–мамыр айларынан 50 000 жазба алынды. Фотолар алынып тасталды (46 961 бейне қалды), кейін кемінде 90 күн бақыланған бейнелер таңдалды.')
    st.write('Мақсатты класс: бақылау сәтіндегі қаралым саны 100 000 немесе одан көп болса — 1, әйтпесе — 0.')
    st.image(str(ROOT/'feature_importance.png'))
    st.dataframe(importance.round(4),hide_index=True)
    st.caption('Permutation Importance: белгіні араластырған кездегі AP өзгерісі. Себеп-салдар байланысын дәлелдемейді.')
elif page == 'Модельдерді салыстыру':
    st.title('Модельдерді салыстыру')
    st.dataframe(comparison.round(4),hide_index=True)
    st.image(str(ROOT/'model_comparison.png'))
    st.write('LightGBM AP бойынша үздік; CatBoost ROC-AUC және Recall бойынша үздік (валидация).')
    st.image(str(ROOT/'threshold_optimization.png'))
elif page == 'Модель нәтижелері':
    st.title('Тест нәтижелері')
    cols=st.columns(3)
    for i,key in enumerate(['Accuracy','Precision','Recall','F1-score','ROC-AUC','AP']):
        cols[i%3].metric(key,f'{test.iloc[0][key]:.4f}')
    st.image(str(ROOT/'confusion_matrix.png'))
    st.warning('116 вирустық бейненің тек 7-еуі анықталды. Жоғары Accuracy сирек класты жақсы анықтайды деген сөз емес.')
else:
    st.title('Жоба туралы')
    st.write('Мақсат: TikTok бейнелерінің вирустық әлеуетін метадеректер негізінде бағалау және үш ML алгоритмін салыстыру.')
    st.write('Train / Validation / Test: 70 / 15 / 15%, стратификацияланған кездейсоқ бөлу. Параметрлер мен шек валидацияда таңдалды.')
    st.subheader('Шектеулер')
    st.markdown('''- Кластардың теңгерімсіздігі.
- Географиялық іріктеу: БАӘ басым, шектеулі буферлік араластыру.
- Бейненің визуалды және дыбыстық мазмұны зерттелмеген.
- Бақылау мерзімі бірдей емес; нақты 90 күндік болжам емес.
- Кездейсоқ бөлу болашақ трендтердегі сапаны растамайды.
- Модель бағасы калибрленбеген, оқу прототипі.''')
    st.write('Технологиялар: Python, pandas, scikit-learn, CatBoost, LightGBM, Streamlit.')
