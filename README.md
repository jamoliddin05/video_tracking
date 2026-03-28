# Video Tracking va Odamlarni Sanash Tizimi

Bu loyiha videolardagi odamlarni real vaqtga yaqin rejimda aniqlash, har bir odamni alohida kuzatish (tracking) va videodagi jami noyob odamlar (unique IDs) sonini hisoblash tizimidir. Loyiha [FastAPI](https://fastapi.tiangolo.com/) asosida qurilgan bo'lib, mijozlar video orqali so'rov yuborishi va natijada qayta ishlangan tayyor (vizualizatsiyali) videoni qabul qilib olishi mumkin.

---

## 🔬 ML Muhandis Nigohida: Texnologiyalar To'plami (Tech Stack)

Ushbu loyihani arxitekturasini loyihalashtirishda eng zamonaviy va samarali Deep Learning hamda Computer Vision yechimlaridan foydalanilgan. Pastroqda har birining nima sababdan tanlangani va vazifasi doirasida ML jihatdan ahamiyati izohlangan.

### 1. RT-DETR (Real-Time DEtection TRansformer)
Obyektlarni taniy olish (Object Detection) uchun `ultralytics` platformasi orqali **RT-DETR** (`rtdetr-l.pt`) modelidan foydalanildi.
- **Nima uchun RT-DETR?** An'anaviy YOLO modellaridan farqli ravishda, Transformer arxitekturasi asosida ishlovchi RT-DETR tasvirlarning global kontekstini ancha yaxshi tushunadi. Transformerlardagi o'zaro diqqat (self-attention) mexanizmlari kadrning turli chekkalaridagi obyektlar va orqa fon munosabatlarini aniqroq ko'ra oladi, shu bilan birga ishlash tezligi optimallashtirilib, real vaqt rejimiga (real-time) moslashtirilgan.
- **Loyiha logikasida:** Model barcha klasslarni taniy olsa ham, odamlarni sanash vazifasi uchun alohida filtr o'rnatilgan (` detections.class_id == 0 `). Bu ortiqcha hisoblashlarni qisqartiradi hamda model foksini faqat odamlarga qaratadi.

### 2. ByteTrack Algoritmi (Kuzatuv/Tracking)
Kadrda ketma-ket qatnashayotgan ko'plab odamlarni kuzatib borish va hisobda adashmaslik (ID switch larning oldini olish) maqsadida **ByteTrack** algoritmi qo'llanildi.
- **Nima uchun ByteTrack?** Ko'plab MOT (Multi-Object Tracking) algoritmlari faqat detektor bergan "yuqori ehtimolli" (high confidence) obyektlarni biriktirish (association) uchun ishlatadi. ByteTrack esa **past ehtimolli** qutilarni ham jarayonga jalb qiladi. Shu tariqa odam to'siq orqasida (occlusion) yashiringanda ishonch miqdori tushishi sababli uni tamoman yo'qotib qo'ymaslik ta'minlanadi. Bu odamlarni qaytadan, oldingi ID bilan tanish xususiyatini kuchaytiradi.

### 3. Supervision (Roboflow)
Computer Vision dasturlash muhitidagi ma'lumotlarni strukturaviy ko'rinishda saqlash, model natijalarini standartlashtirish hamda obyektlarga izoh çizish (annotating) uchun [Supervision](https://supervision.roboflow.com/latest/) ishlatildi.
- Bounding Box (`sv.BoxAnnotator`) va Text yozuvini (`sv.LabelAnnotator`) to'g'ridan-to'g'ri `cv2` yordamida chizish natijasida juda katta, tozalash va yurgizish qiyin bo'lgan iflos pyton kod vujudga kelardi.
- Supervision abstarktsiyasi yordamida Ultralytics topgan ma'lumotlarni birdaniga ByteTrack deteksiyasiga tez konvertatsiya qilish yo'lga qo'yildi va bu tizimning tozaligi (Code readability) ga ijobiy hissa qo'shdi. Videoni kadrmasi-kadr o'qitish moduli `sv.process_video` orqali optimal yechimga keltirildi.

### 4. FastAPI (Model Inference Server)
Yaratilgan ML va CV yechimlarini real-life production environment (işlab chiqarish muhitida) da ishlatiladigan tizim qismlariga eng oson yetkazib beruvchi freymvork sifatida FastAPI tanlandi.
- API video uzatmalarni `.mp4` yoki `.mov` formatda qabul qilib oladi.
- Bu jarayon `tempfile` kutubxonasi yordamida operatsion sistemaning vaqtinchalik disk qavatida asinxron faylga yozilib ishlov berishga yuboriladi. 
- Shuningdek eng xavfli xatolar (OOM - Out of memory) ni oldini olish va vaqtinchalik xotirani tozalash jarayoni (cleaning garbage) model o'z ishini bajarib bo'lganidan so'ng `BackgroundTasks` mexanizmiga yuklatilgan. Natijada foydalanuvchiga hech qanday kechikishsiz hisoblangan video taqdim qilinadi.

---

## 🛠 O'rnatish va Ishga Tushirish

Loyihani o'z lokal muhitingizda sinab ko'rishingiz uchun quyidagilarni bajaring:

**1. Virtual muhitni faollashtiring yoki kerakli kutubxonalarni o'rnating:**
```bash
# Agar requirements.txt mavjud bo'lsa
pip install -r requirements.txt

# Aks holda asosiy paketlar quyidagilardir:
pip install fastapi uvicorn python-multipart opencv-python ultralytics supervision
```

**2. Sernerni ishga tushiring:**
```bash
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

**3. Test qilish:**
Brauzer yoki Postman orqali `http://localhost:8000/docs` manziliga kiring va maxsus yaratilgan interfeysdan foydalanib o'zingizning `.mp4` faylingizni `POST /process_video` ga yuklang.
