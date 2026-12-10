"""Fictional tickets with Arabic and English in the same conversation."""

from authoring import edit, ready, turn


def missing(text, **fields):
    return turn(text, "NEED_INFO", **fields)


mixed = [
    ("single_complete", [ready("أنا [[PERSON|دارين الأفنان]]. The delivery from [[CASE_REF|MX-5101]] is overdue. العنوان [[ADDRESS|٦ ممشى الغيم التجريبي، شقة ١٢]] والبريد [[EMAIL|darin01@sample.invalid]].", ("delivery_delay", "is overdue"), name=True)]),
    ("single_complete", [ready("ودي أرجع الـ headset من order [[CASE_REF|H5102-RT]]. For pickup use [[PHONE|+1 202-555-0182]]. حساب الدفع التجريبي [[FINANCIAL_ID|TEST-REF-5102]].", ("return_request", "ودي أرجع"))]),
    ("single_complete", [ready("The package [[CASE_REF|PK-٥١٠٣]] arrived والمرآة مكسورة. Recipient [[PERSON|سنا الشاطئ]] at [[ADDRESS|2 Imaginary Bay Road, Unit 7]].", ("damaged_item", "المرآة مكسورة"), name=True)]),
    ("single_complete", [ready("الطلب [[CASE_REF|WB/5104]] ما وصل although the window closed yesterday. Contact me at [[EMAIL|track04@sample.invalid]]; mobile [[PHONE|202 555 0184]].", ("delivery_delay", "ما وصل"))]),
    ("single_complete", [ready("[[PERSON|Mira Fern]] here. أبغى أرجع الشنطة من [[CASE_REF|T-٥١٠٥-ر]]. The test receipt card identifier is [[FINANCIAL_ID|0000 0000 0000 5105]].", ("return_request", "أبغى أرجع الشنطة"), name=True)]),
    ("single_complete", [ready("رقم [[CASE_REF|MX5106D]] for the order where the bowl arrived chipped. العنوان [[ADDRESS|٩ شارع الفانوس التجريبي، وحدة ٥]]. Callback [[PHONE|+1 202 555 0186]].", ("damaged_item", "bowl arrived chipped"))]),
    ("single_complete", [ready("The item in [[CASE_REF|QR-5107]] is the wrong size وأبي أرجعه. Please email [[EMAIL|size07@sample.invalid]] for the pickup from [[ADDRESS|10 Illustrative Gate, Flat 4]].", ("return_request", "أبي أرجعه"))]),
    ("single_missing", [missing("Can support follow up معي بخصوص طلب؟")]),
    ("single_missing", [missing("الكوب وصل مكسور and I can't find the confirmation yet.", issue=("damaged_item", "الكوب وصل مكسور"))]),
    ("single_missing", [missing("I have order [[CASE_REF|MX-5110]]. أبي مساعدة عليه، وهذا الإيميل [[EMAIL|help10@sample.invalid]].", order=0)]),
    ("multi_complete", [
        ready("معك [[PERSON|يارا السكون]]. The parcel [[CASE_REF|MX-5111-A]] was due this morning, but it hasn't arrived. جوالي [[PHONE|+1 202-555-0191]].", ("delivery_delay", "it hasn't arrived"), name=True),
        turn("نفس المرجع [[CASE_REF|MX-5111-A]] on the confirmation.", "READY", order=0),
        edit("Make it one sentence بالعربي.", "Use one sentence in Arabic.")]),
    ("multi_complete", [
        ready("Return request للطلب [[CASE_REF|R-٥١١٢]]. Pickup from [[ADDRESS|٥ شارع السهل الافتراضي، شقة ٦]]. Contact [[EMAIL|return12@sample.invalid]].", ("return_request", "Return request")),
        turn("تصحيح للرقم: [[CASE_REF|R-٥١١٢]] incorrect. Use [[CASE_REF|R-٥٢١٢]] instead.", "READY", order=1, correction=True),
        edit("Shorten it, بس لا تعد بالموافقة.", "Give a brief next step without promising approval.")]),
    ("multi_complete", [
        ready("The chair arrived with a snapped leg في [[CASE_REF|BX/5113]]. المستلمة [[PERSON|نهال الغيمة]]. Email [[EMAIL|chair13@sample.invalid]].", ("damaged_item", "arrived with a snapped leg"), name=True),
        turn("Maybe it was [[CASE_REF|BX/9613]]، عندي نسختين من نفس الطلب وما أدري.", "REVIEW_REQUIRED", review="conflicting references")]),
    ("multi_complete", [
        ready("أنا [[PERSON|عادل الوتر]]. الطلب [[CASE_REF|BOX-5114]] didn't arrive by the delivery date. Payment test account [[FINANCIAL_ID|TEST-PAY-5114]] shows in the sample PDF.", ("delivery_delay", "didn't arrive by the delivery date"), name=True),
        edit("Please keep the explanation قصيرة وبدون تفاصيل الحساب.", "Use a brief explanation and omit financial details."),
        turn("Confirmed, [[CASE_REF|BOX-5114]] is the right order.", "READY", order=0)]),
    ("multi_complete", [
        ready("أحتاج أرجع size 38 من [[CASE_REF|VX5115S]]. The registered contact is [[PHONE|+1 (202) 555-0195]].", ("return_request", "أحتاج أرجع")),
        turn("Account holder [[PERSON|Nabil Crest]] هو صاحب الطلب.", "READY", name=0),
        edit("Write it in English and keep it friendly، ولا تكرر الجوال.", "Use friendly English and omit the phone number.")]),
    ("multi_missing", [
        missing("I need help with طلب من المتجر."),
        missing("The package is running late بس ما لقيت رقم الطلب.", issue=("delivery_delay", "running late"))]),
    ("multi_missing", [
        missing("Could you follow up على رسالتي؟"),
        missing("باقي ما عندي details، برجع لكم إذا لقيت الإيصال.")]),
    ("multi_missing", [
        missing("الشاشة cracked. أنا [[PERSON|رند التلال]]، contact [[PHONE|+1 202-555-0198]].", issue=("damaged_item", "الشاشة cracked"), name=0),
        ready("Found it، رقم الطلب [[CASE_REF|D-5118-AR]]."),
        edit("Please keep the photo request واضح وبالعربي.", "Briefly request a damage photo in Arabic.")]),
    ("multi_missing", [
        missing("Follow-up for [[CASE_REF|CS-5119]]. للتواصل [[EMAIL|case19@sample.invalid]]؛ حساب الاختبار [[FINANCIAL_ID|TEST-INV-5119]].", order=0),
        turn("السبب: I need to return the unopened charger.", "READY", issue=("return_request", "return the unopened charger"))]),
    ("multi_missing", [
        missing("معكم [[PERSON|Amani Lake]]. Checking my order، الإيميل [[EMAIL|amani20@sample.invalid]].", name=0),
        ready("Still no delivery for order [[CASE_REF|DL-5120-X]] بعد ما انتهى الوقت المحدد.", ("delivery_delay", "Still no delivery")),
        turn("Correction: المرجع كان غلط. استخدموا [[CASE_REF|DL-5220-X]].", "READY", order=0, correction=True)]),
]
