"""Kazakh project copy and audited historical constants."""
SOURCE_URL = "https://huggingface.co/datasets/datasocial/tiktok-5.6B-videos"
GITHUB_URL = "https://github.com/enkh75/viral-ai-tiktok"
TITLE = "TikTok бейнелерінің вирусша таралуын болжау"
AUTHORS = ("Даулетбек Энхара", "Дәуренқызы Ақбота")
PAGES = (
    "Басты бет", "Болжам жасау", "Датасет", "Деректерді талдау", "ML әдістемесі",
    "Эксперименттер", "Fine-tuning", "Модельдерді салыстыру",
    "Модель нәтижелері", "Метрикалар", "Қорытынды",
)
METRICS = ["AP", "ROC-AUC", "Precision", "Recall", "F1-score", "Accuracy"]
LEGACY_CM = {"TN": 6830, "FP": 80, "FN": 109, "TP": 7}

FEATURES = {
    "duration_sec": "Бейне ұзақтығы, секунд", "caption_length": "Сипаттамадағы таңба саны",
    "word_count": "Бос орын бойынша бөлінген сөздер саны", "hashtag_count": "Хэштегтер саны",
    "mention_count": "Аталымдар саны", "post_hour": "Жариялау сағаты, UTC",
    "day_of_week": "Апта күні, дүйсенбі = 0", "is_weekend": "Демалыс күні",
    "country": "Ел коды", "language": "Тіл коды",
    "emoji_count": "Эмодзи саны", "question_count": "Сұрақ белгілерінің саны",
    "exclamation_count": "Леп белгілерінің саны", "has_caption": "Сипаттамасы бар",
    "has_hashtag": "Хэштегі бар", "avg_word_length": "Сөздің орташа ұзындығы",
    "hashtag_ratio": "Хэштегтер саны / max(сөздер саны, 1)",
    "hour_sin": "UTC сағатының синусы", "hour_cos": "UTC сағатының косинусы",
}
SCHEMA = {
    "uint64": "video_id sound_id product_id seller_id views likes comments shares saves downloads",
    "UTC timestamp (ms)": "posted_at stats_updated_at",
    "string": "country language type caption branded_content",
    "uint32": "duration_ms",
    "uint8": "image_count is_ad is_shop_video is_ai_generated not_recommended_for_fyp sound_muted",
    "uint16": "width height",
    "list": "hashtags hashtag_ids mentions on_screen_text",
    "float32": "engagement_rate",
}
METHODS = {
    "Dummy Classifier": "Ең жиі класты болжайды. Сирек класс үлесі AP үшін салыстыру деңгейін береді.",
    "Logistic Regression": "Мәтін мен санаттардың сирек векторларымен жұмыс істейтін түсінікті сызықтық модель.",
    "CatBoost": "Ел мен тіл сияқты санаттарды тікелей пайдаланып, олардың өзара ықпалын үйренеді.",
    "LightGBM": "Метадеректердің сызықтық емес байланыстарын жылдам табатын ағаш бустингі.",
    "Random Forest": "Әртүрлі ағаштардың бағасын орташалайды. Бустингті параллель ағаш ансамблімен салыстыруға мүмкіндік береді.",
    "XGBoost": "Тереңдік пен тұрақтандыру параметрлері бар градиенттік бустинг. LightGBM-ге тәуелсіз ағаштық салыстыру.",
}
EXPERIMENTS = {
    "E0": ("Бастапқы модельдер", "Төрт бастапқы алгоритм салыстыру негізін береді."),
    "E1": ("Random Oversampling", "Сирек видеоларды оқыту қатпарында қайта іріктеу AP көрсеткішін арттыруы мүмкін."),
    "E2": ("SMOTENC", "Сандық және санаттық белгілерді ескеретін синтетикалық үлгілер AP көрсеткішін жақсартуы мүмкін."),
    "E3": ("Advanced Feature Engineering", "Тыныс белгілері, эмодзи және уақыт циклі тартымдылық туралы қосымша белгі бере алады."),
    "E4": ("TF-IDF", "Сипаттаманың лексикасы мәтін ұзындығынан бөлек сигнал беруі мүмкін."),
    "E5": ("LightGBM параметрлері", "Кіші ағаштар мен тұрақтандыру артық үйренуді шектеуі мүмкін."),
    "E6": ("CatBoost параметрлері", "Тереңдік, ағаш саны және L2 дәрежесі сирек кластың рангіне әсер етуі мүмкін."),
    "E7": ("Logistic Regression параметрлері", "L1/L2 тұрақтандыруы сирек санаттардың ықпалын реттей алады."),
    "E8": ("Random Forest және XGBoost", "Ағаштардың балама ансамбльдері бастапқы әдістердің AP деңгейін басып оза алады."),
    "E9": ("Әдістерді біріктіру", "Кросс-валидациядағы нәтижелі әдістерді немесе екі модель бағасын біріктіру қосымша сигнал беруі мүмкін."),
    "E10": ("Тәуелсіз уақыттық тест", "Кандидат кейінгі кезеңде де бастапқы LightGBM-нен жоғары AP көрсете алады."),
    "E11": ("VIRAL-160K бойынша қайта оқыту",
            "Жарияланымдар мен елдер санының артуы LightGBM-нің кейінгі айлардағы AP мәнін өзгерте алады."),
}
