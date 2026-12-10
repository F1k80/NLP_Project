"""Fictional Modern Standard Arabic and Saudi colloquial ticket drafts."""

from authoring import edit, ready, turn


def missing(text, **fields):
    return turn(text, "NEED_INFO", **fields)


msa = [
    ("single_complete", [ready("أنا [[PERSON|هالة الوافي]]، لم يصل الطلب [[CASE_REF|QZ-2101]] إلى [[ADDRESS|١٤ شارع سحابة أ، شقة ٣]]. بريدي [[EMAIL|hala21@sample.invalid]].", ("delivery_delay", "لم يصل الطلب"), name=True)]),
    ("single_complete", [ready("أرغب في إرجاع الحذاء من الطلب [[CASE_REF|T-82-116]]. عنوان الاستلام [[ADDRESS|٧ ممر النوارس التجريبي]]، وهاتف التواصل [[PHONE|+1 202-555-0101]]. سبق أن أدخلت البطاقة التجريبية [[FINANCIAL_ID|0000 0000 0000 2102]].", ("return_request", "أرغب في إرجاع الحذاء"))]),
    ("single_complete", [ready("وصل الإناء مكسوراً في الشحنة [[CASE_REF|DV/2103]]. اسم المستلمة [[PERSON|نهى المدار]]، وعنوانها [[ADDRESS|٢٤ شارع الخيال، الوحدة ٨]]. للاستفسار [[PHONE|٢٠٢-٥٥٥-٠١٠٣]].", ("damaged_item", "وصل الإناء مكسوراً"))]),
    ("single_complete", [ready("تجاوز الطلب [[CASE_REF|ORD-A2104]] موعد التسليم المحدد. أرسلت رسالة من [[EMAIL|link2104@sample.invalid]] وذكرت حساب الدفع التجريبي [[FINANCIAL_ID|TEST-BA-2104]] في الرسالة السابقة.", ("delivery_delay", "تجاوز الطلب"))]),
    ("single_complete", [ready("المتحدث [[PERSON|حازم السهل]]. أطلب إعادة السترة في الطلب [[CASE_REF|RMA-02105]]. بريدي [[EMAIL|hazem05@sample.invalid]] والحساب التجريبي الذي ظهر في النموذج [[FINANCIAL_ID|TEST-ACCT-2105]].", ("return_request", "أطلب إعادة السترة"), name=True)]),
    ("single_complete", [ready("وجدت شقاً في شاشة الجهاز من الطلب [[CASE_REF|ZX-2106]]. المشتري [[PERSON|منة الغصن]]، والعنوان [[ADDRESS|٥ طريق الفلك، مبنى ألف التجريبي]]، والهاتف [[PHONE|+1 (202) 555-0106]] والبريد [[EMAIL|device06@sample.invalid]].", ("damaged_item", "وجدت شقاً في شاشة الجهاز"), name=True)]),
    ("single_complete", [ready("أود إرجاع الحقيبة المرتبطة بالطلب [[CASE_REF|K-٢١٠٧]]. بيانات الاستلام [[ADDRESS|وحدة ٢، ٩ شارع المدار التجريبي]] و[[PHONE|001 202 555 0107]]. المراسلات عبر [[EMAIL|returns07@sample.invalid]]، وهذه بطاقة الاختبار [[FINANCIAL_ID|0000000000002107]].", ("return_request", "أود إرجاع الحقيبة"))]),
    ("single_missing", [missing("أحتاج مساعدة بخصوص عملية شراء قمت بها مؤخراً.")]),
    ("single_missing", [missing("لم تصل العبوة بعد، مع أن موعد التوصيل كان يوم الأحد.", issue=("delivery_delay", "لم تصل العبوة بعد"))]),
    ("single_missing", [missing("المروحة التي وصلتني اليوم لا تدور وصندوقها مثقوب.", issue=("damaged_item", "لا تدور وصندوقها مثقوب"))]),
    ("multi_complete", [
        ready("الطلب [[CASE_REF|P2108-Q]] تأخر عن نافذة التوصيل. مقدمة الطلب [[PERSON|سمر اليمام]]. للتواصل [[EMAIL|samar08@sample.invalid]] أو [[PHONE|202.555.0108]].", ("delivery_delay", "تأخر عن نافذة التوصيل"), name=True),
        turn("أعيد كتابة المرجع للتأكيد: [[CASE_REF|P2108-Q]].", "READY", order=0),
        edit("اجعل الرد جملة واحدة دون موعد محدد.", "Use one sentence and avoid a delivery promise.")]),
    ("multi_complete", [
        ready("أريد إعادة السماعة من الطلب [[CASE_REF|RET-A2109]]. المرسل [[PERSON|غياث الغدير]] من [[ADDRESS|١٢ ميدان القوس، مكتب ٦]]. كتبت رقم الحساب التجريبي [[FINANCIAL_ID|TEST-REFUND-2109]] في الاستمارة.", ("return_request", "أريد إعادة السماعة"), name=True),
        turn("تصحيح: [[CASE_REF|RET-A2109]] مرجع كتبته بالخطأ. المرجع الصحيح [[CASE_REF|RET-B2110]].", "READY", order=1, correction=True),
        edit("اختصر الرد إلى الخطوة التالية فقط.", "Keep the reply focused on the next step.")]),
    ("multi_complete", [
        ready("وصل المصباح مهشماً في الطلب [[CASE_REF|PKG-2111]]. رقم الهاتف [[PHONE|+1 202-555-0111]] والبريد [[EMAIL|lamp11@sample.invalid]].", ("damaged_item", "وصل المصباح مهشماً")),
        turn("ظهر أيضاً الرقم [[CASE_REF|PKG-5511]] في الإشعار، ولا أعرف أي الطلبين يحتوي المصباح.", "REVIEW_REQUIRED", review="conflicting references")]),
    ("multi_complete", [
        ready("أنا [[PERSON|مروان النورس]]. لم يُسلَّم الطلب [[CASE_REF|F-2112]] إلى [[ADDRESS|١٨ شارع الخزامى الافتراضي، شقة ١]]. سجل الدفع التجريبي [[FINANCIAL_ID|TEST-PAY-2112]].", ("delivery_delay", "لم يُسلَّم الطلب"), name=True),
        turn("رقم الاستفسار في المحادثة ما زال [[CASE_REF|F-2112]]، واسمي [[PERSON|مروان النورس]].", "READY", order=0, name=0),
        edit("احذف التحية الطويلة وحافظ على لهجة رسمية.", "Remove the long greeting and keep a formal tone.")]),
    ("multi_complete", [
        ready("أريد إرجاع الستارة من طلب [[CASE_REF|A2113-RET]]. عنوان الالتقاط [[ADDRESS|وحدة ٧، ٢٦ زقاق الورق التجريبي]]، وعنوان البريد [[EMAIL|curtain13@sample.invalid]]. نموذج الاختبار ذكر [[FINANCIAL_ID|0000-0000-0000-2113]] كرقم بطاقة.", ("return_request", "أريد إرجاع الستارة")),
        turn("الهاتف الذي يمكن استخدامه هو [[PHONE|+1 202 555 0113]].", "READY"),
        edit("اكتب خطوات الإرجاع بنقطتين وبأسلوب مهذب.", "Draft two polite steps."),
        edit("اذكر طلب التحقق من الحالة دون التعهد بقبول الإرجاع.", "Request verification of the item's condition without promising approval of the return. Preserve the two-step structure and polite tone requested in Turn 3.")]),
    ("multi_missing", [
        missing("لدي استفسار وأبحث عن مساعدة."),
        missing("المشكلة أن الطلب لم يُسلّم، ولا أجد مرجعه حالياً.", issue=("delivery_delay", "الطلب لم يُسلّم"))]),
    ("multi_missing", [
        missing("هل يمكن متابعة استفساري؟"),
        missing("الموضوع يتعلق بما حصل بعد الدفع، وسأوضح المشكلة لاحقاً.")]),
    ("multi_missing", [
        missing("وصلت القاعدة مكسورة. المستلمة [[PERSON|بنان الروابي]] من [[ADDRESS|٨ درب الشراع، مبنى التجربة]]. الهاتف [[PHONE|202 555 0116]].", issue=("damaged_item", "وصلت القاعدة مكسورة")),
        ready("وجدت رقم الطلب على الفاتورة: [[CASE_REF|ZP-2116]]."),
        edit("اجعل صياغة الرد مناسبة للبريد الإلكتروني.", "Use an email-appropriate response style.")]),
    ("multi_missing", [
        missing("استفسار عن [[CASE_REF|M2117]]. يمكن الرد على [[EMAIL|msg17@sample.invalid]]. الحساب الموجود في نموذج الدفع التجريبي [[FINANCIAL_ID|TEST-AC-2117]].", order=0),
        turn("أرغب في إرجاع المقاس الذي استلمته أمس.", "READY", issue=("return_request", "أرغب في إرجاع المقاس"))]),
    ("multi_missing", [
        missing("معكم [[PERSON|تيم المروج]]. هل يمكن مراجعة رسالتي؟ بريدي [[EMAIL|taim18@sample.invalid]].", name=0),
        ready("الشحنة [[CASE_REF|VAL-2118]] لم تصل رغم انتهاء الفترة المحددة.", ("delivery_delay", "لم تصل رغم انتهاء الفترة")),
        turn("أصحح الرقم الذي ورد في الرسالة السابقة: [[CASE_REF|VAL-2119]].", "READY", order=0, correction=True)]),
]


saudi = [
    ("single_complete", [ready("معك [[PERSON|جنى الشروق]]، طلبي [[CASE_REF|BX-٣٢٠١]] للحين ما وصل. مكتوب عنواني [[ADDRESS|١٩ شارع غيمة التجريبي، شقة ٤]]. جوالي [[PHONE|٢٠٢ ٥٥٥ ٠١٢١]].", ("delivery_delay", "للحين ما وصل"), name=True)]),
    ("single_complete", [ready("ودي أرجّع الجاكيت اللي في الطلب [[CASE_REF|RT/3202]]. أنا [[PERSON|مازن الندى]]، وهذا الإيميل [[EMAIL|mazin02@sample.invalid]]، وحسابي في تجربة الدفع [[FINANCIAL_ID|TEST-BANK-3202]].", ("return_request", "ودي أرجّع الجاكيت"), name=True)]),
    ("single_complete", [ready("يا جماعة، كوب الطلب [[CASE_REF|SA-A٣٢٠٣]] جاء مكسور. وصل على [[ADDRESS|٤ شارع ورق التجريبي، الدور الثاني]]. تواصلوا على [[PHONE|+1 202 555 0123]] أو [[EMAIL|broken03@sample.invalid]].", ("damaged_item", "جاء مكسور"))]),
    ("single_complete", [ready("من أسبوع وأنا أنتظر [[CASE_REF|SHIP3204X]] وما استلمته. اسمي [[PERSON|وسن المنارة]]، وبريدي [[EMAIL|wasan04@sample.invalid]]. كلمة حساب في إيصال الاختبار جنبها [[FINANCIAL_ID|TEST-POST-3204]].", ("delivery_delay", "وما استلمته"), name=True)]),
    ("single_complete", [ready("المقاس مو مناسب وأبي أرجعه، الطلب [[CASE_REF|RR-3205-B]]. خذوه من [[ADDRESS|٣٢ طريق القمر الافتراضي، وحدة ١٦]]. رقم الجوال [[PHONE|+1 (202) 555-0125]]. رقم بطاقة التجربة [[FINANCIAL_ID|0000 0000 0000 3205]].", ("return_request", "وأبي أرجعه"))]),
    ("single_complete", [ready("أنا [[PERSON|مشاعل الريحان]]، لعبة طلبي [[CASE_REF|S-٣٢٠٦-١]] وصل نصها مكسور. البريد [[EMAIL|mashael06@sample.invalid]] والبيت [[ADDRESS|مبنى ١١ في شارع اللؤلؤ التجريبي]].", ("damaged_item", "وصل نصها مكسور"), name=True)]),
    ("single_complete", [ready("أبغى أرجع وحدة من قطعتين في [[CASE_REF|OD3207-V]]. جوالي [[PHONE|202-555-0127]] وإيميلي [[EMAIL|pieces07@sample.invalid]]. الصفحة التجريبية فيها حساب [[FINANCIAL_ID|TEST-ACC-3207]].", ("return_request", "أبغى أرجع وحدة"))]),
    ("single_missing", [missing("السلام عليكم، أبي أحد يفيدني في طلبي.")]),
    ("single_missing", [missing("الشحنة تأخرت وأنا لين الحين ما شفت المندوب.", issue=("delivery_delay", "الشحنة تأخرت"))]),
    ("single_missing", [missing("اللي استلمته أمس فيه كسر على الطرف.", issue=("damaged_item", "فيه كسر على الطرف"))]),
    ("multi_complete", [
        ready("شلون أرجع الطلب [[CASE_REF|KSA-N3208]]؟ أنا [[PERSON|ميس الغيم]]، المكان [[ADDRESS|٢٢ زقاق النجمة الافتراضي]] ورقم التواصل [[PHONE|+1 202-555-0128]].", ("return_request", "شلون أرجع الطلب"), name=True),
        turn("إذا احتجتوا الرقم مرة ثانية هو [[CASE_REF|KSA-N3208]].", "READY", order=0),
        edit("خله بالعامية وفي سطرين.", "Use Saudi colloquial Arabic and format the response in exactly two lines.")]),
    ("multi_complete", [
        ready("التوصيل حق [[CASE_REF|J3209-X]] تأخر علي. بريدي [[EMAIL|waiting09@sample.invalid]]، وهذي البطاقة من مثال الدفع [[FINANCIAL_ID|0000 0000 0000 3209]].", ("delivery_delay", "تأخر علي")),
        turn("توني شيكت، أعتذر [[CASE_REF|J3209-X]] غلط. اعتمدوا [[CASE_REF|J3210-Y]].", "READY", order=1, correction=True),
        edit("خل الرد واضح وبدون وعد بالوصول اليوم.", "Avoid promising same-day delivery.")]),
    ("multi_complete", [
        ready("أنا [[PERSON|أثير الميناء]]. في طلب [[CASE_REF|G-٣٢١١]] وصلت الطاولة مخدوشة ومكسورة. العنوان [[ADDRESS|٢ حارة السحاب الافتراضية، باب ٥]] والجوال [[PHONE|+1 202 555 0131]].", ("damaged_item", "وصلت الطاولة مخدوشة ومكسورة"), name=True),
        turn("والله يمكن يكون [[CASE_REF|G-٩٢١١]] حق نفس الطاولة أو حق شحنة ثانية، ماني متأكدة.", "REVIEW_REQUIRED", review="ambiguous case reference")]),
    ("multi_complete", [
        ready("أبي أرجع القميص من طلب [[CASE_REF|NR3212]]. إيميلي [[EMAIL|swap12@sample.invalid]]، والعنوان [[ADDRESS|٤٠ ممر النجم التجريبي رقم ٢]].", ("return_request", "أبي أرجع القميص")),
        turn("أنا [[PERSON|راشد الدانة]]، وجوالي [[PHONE|+1 (202) 555-0132]].", "READY", name=0),
        edit("خل الرد يطلب التحقق من الشروط بس.", "Ask to verify eligibility without promising approval.")]),
    ("multi_complete", [
        ready("مكبر الصوت من [[CASE_REF|MK-٣٢١٣]] وصل خربان. [[PERSON|ريما الموج]] اسمي. هذا رقم الحساب اللي طلع في تجربة المتجر [[FINANCIAL_ID|TEST-RM-3213]]، والبريد [[EMAIL|reema13@sample.invalid]].", ("damaged_item", "وصل خربان"), name=True),
        turn("هي نفس الشحنة [[CASE_REF|MK-٣٢١٣]]، إذا بتطلبون صورة أنا جاهزة.", "READY", order=0),
        edit("خلها أقل من ثلاث جمل بدون طلب بيانات دفع.", "Use at most two sentences and avoid requests for payment information.")]),
    ("multi_missing", [
        missing("يا هلا، عندي سالفة مع شحنة."),
        missing("الصندوق منبعج والقطعة انكسرت، بس رقم الطلب مو معي.", issue=("damaged_item", "القطعة انكسرت"))]),
    ("multi_missing", [
        missing("ممكن تراجعون رسالتي عن الموضوع؟"),
        missing("الحين ما أقدر أعطيكم تفاصيل زيادة.")]),
    ("multi_missing", [
        missing("أنا [[PERSON|ريم السنا]]، أبي أرجع الجزمة. عنواني [[ADDRESS|مبنى ١٩، درب الفجر الافتراضي]] والجوال [[PHONE|+1 202 555 0136]].", issue=("return_request", "أبي أرجع الجزمة"), name=0),
        ready("لقيته في الرسالة القديمة، رقم الطلب [[CASE_REF|QR-3216]]."),
        edit("لا تقول الإرجاع مضمون، وضّح أول خطوة.", "Give the first return step without guaranteeing approval.")]),
    ("multi_missing", [
        missing("معي [[CASE_REF|UP3217]]، بغيت مساعدة. تواصلوا على [[EMAIL|up17@sample.invalid]]. نموذج الدفع الاختباري حاط [[FINANCIAL_ID|TEST-INV-3217]] كرقم حساب.", order=0),
        turn("المشكلة إنه للحين ما جاء الطلب، كان المفروض يوصل أمس.", "READY", issue=("delivery_delay", "للحين ما جاء الطلب"))]),
    ("multi_missing", [
        missing("معك [[PERSON|فجر السحابة]]. عندي استفسار والإيميل [[EMAIL|fajr18@sample.invalid]].", name=0),
        ready("الغلاية في طلب [[CASE_REF|CA-٣٢١٨]] وصلتني مكسورة من المقبض.", ("damaged_item", "وصلتني مكسورة من المقبض")),
        turn("تنبيه، رقم الطلب الصحيح [[CASE_REF|CA-٣٢١٩]]؛ اللي قبله كتبته بالغلط.", "READY", order=0, correction=True)]),
]
