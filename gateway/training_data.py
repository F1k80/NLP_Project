"""Independent source-window and fictional support corpus preparation."""

from collections import Counter
from hashlib import sha256
import json
import random
import re
from string import Formatter
import unicodedata

from .adapter import extraction_example
from .contextual import candidate_spans, spans_as_mentions
from .core import Span, validate_spans
from .data_sources import SOURCES, parse_source_spans


SEED = 20261210
PUBLIC_TRAIN = 700
PUBLIC_DEV = 120
SPLITS = ("train", "dev")
FIELD_TYPES = {
    "person": "PERSON", "email": "EMAIL", "phone": "PHONE", "address": "ADDRESS",
    "ref": "CASE_REF", "new_ref": "CASE_REF", "financial": "FINANCIAL_ID",
}
# Fixed families for independent fictional extraction data.
# Development families are held out as whole templates.
FAMILIES = {
    "en": {
        "train": (
            "The parcel containing my {product} hasn't arrived. The order reference is {ref}. My name is {person}.",
            "Please arrange a return for the {product}; order {ref}, contact {email}.",
            "Collection details for {person}: {address}. Telephone {phone}. The item is broken.",
            "My payment account is {financial}. Check the purchase reference {ref} before arranging the refund.",
            "Correction: replace {ref} with {new_ref} in the delayed-shipment ticket.",
            "Please acknowledge this receipt: {person}, {email}, {phone}. I haven't found the order number.",
            "Use {ref} to check the package. I copied {ref} again because the tracking page is blank.",
            "The {product} costs {price} SAR and delivery normally takes {days} days.",
            "Revise the reply using {tone} wording and {edit_format}, without promising compensation.",
            "A damaged {product} reached {address}. The card is {financial}; the return reference is unavailable.",
        ),
        "dev": (
            "Return collection contact for {person} is {phone}, at {address}. Request identifier: {ref}.",
            "The customer {person} supplied {email}; the payment identifier {financial} belongs to that case. Repeat {ref}.",
            "Is delivery within {days} days still available? I paid {price} SAR. Please use plain language.",
        ),
    },
    "ar": {
        "train": (
            "معكم {person}، تأخر وصول {product} المرتبط برقم الطلب {ref}.",
            "أحتاج إعادة {product}. مرجع الطلب {ref} وبريد المراسلة {email}.",
            "بيانات استلام المرتجع: {person}، {address}، ورقم التواصل {phone}.",
            "أبغى أرجع {product}، حساب الدفع {financial}. رقم العملية {ref}.",
            "أرسلت لكم مرجع الطلب {ref} بالغلط. المرجع الصحيح {new_ref}.",
            "أنا {person}، {product} وصل مكسور. للتواصل {phone} أو {email}. رقم الطلب ما هو معي.",
            "كتبت لكم الطلب {ref} مرتين للتأكيد: {ref}. الشحنة للحين ما وصلت.",
            "سعر {product} هو {price} ريال والتوصيل خلال {days} أيام.",
            "لو سمحت خلي الرد بصياغة {tone} و{edit_format}، بدون وعد بموعد محدد.",
            "وصل المنتج تالف إلى {address}. الحساب المسجل للدفع {financial}، ما عندي المرجع الآن.",
        ),
        "dev": (
            "صاحبة طلب جمع المرتجع {person}. الموعد يحتاج تنسيق عبر {phone} إلى عنوان {address}؛ الطلب {ref}.",
            "وردت ملاحظة باسم {person}، وبها البريد {email} ومعرف الحساب {financial}. نحتاج متابعة التذكرة {ref}.",
            "كم تتوقعون مدة الشحن إذا طلبت {product}؟ السعر {price} ريال وذكرتم {days} أيام.",
        ),
    },
    "mixed": {
        "train": (
            "This is {person}، الشحنة حقت {product} delayed. Order number {ref}.",
            "أبغى return للمنتج. Contact email: {email}, order reference {ref}.",
            "Please schedule pickup باسم {person} عند {address}، phone {phone}.",
            "Payment account {financial} موجود في الطلب {ref}، can you check the refund?",
            "Correction للطلب: new reference {new_ref} replaces {ref}.",
            "المنتج is damaged. Customer {person}, reach me at {email} or {phone}. ما أعرف المرجع.",
            "Ticket number {ref} للتأكيد؛ I wrote {ref} because the package didn't arrive.",
            "Price for {product} is {price} SAR. مدة الشحن {days} أيام.",
            "اكتب الرد in {tone} wording and {edit_format}، بدون ضمان الاسترجاع.",
            "The {product} وصل تالف إلى {address}؛ payment account {financial}، وما عندي order number.",
        ),
        "dev": (
            "Return collected from {address}, اتصلوا على {phone} باسم {person}. Ref {ref}.",
            "تواصلوا مع {person} at {email}. Account identifier {financial}; check case reference {ref}.",
            "كم total days للتوصيل؟ السعر {price} SAR، والشحن تقريباً {days} days.",
        ),
    },
}

NAMES_EN = (
    "Imani Vale", "Celeste Rowan", "Kian Fielding", "Milo Ashford", "Hazel Hartwell",
    "Daria Quinn", "Avery Sinclair", "Niko Linden", "Mira Calder", "Rhea Arden",
    "Amir Fairchild", "Talia Brighton", "Hana Wells", "Elio Mercer", "Rami Brook",
    "Maren Flint", "Naila Rhodes", "Owen Reed", "Lila Moss", "Tariq Hawthorne",
)
NAMES_AR = (
    "سامية النجار", "نزار الجبلي", "تالا الرشدان", "أروى الحور", "ميس الشرفي",
    "جودان عارف", "لؤي النسري", "يمام الكندي", "رغد ابن ثابت", "رهف الفياض",
    "أمجد السرو", "مرام الجندي", "ليث الحداد", "سندس الحسن", "هناء الصواف",
    "سلطان النخلي", "عبير الراشد", "لانا شريف", "ندى الصفار", "ليان الفواز",
)
PRODUCTS_EN = ("desk lamp", "ceramic cup", "tea kettle", "linen cover", "storage box", "wooden tray")
PRODUCTS_AR = ("المصباح", "الكوب الخزفي", "إبريق الشاي", "غطاء الكتان", "صندوق الحفظ", "الصينية الخشبية")


def digest(value):
    return sha256(value.encode("utf-8")).hexdigest()


def normalized(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def template_key(text, spans):
    parts, cursor = [], 0
    for start, end, label in spans:
        parts.extend((text[cursor:start], "[" + label + "]"))
        cursor = end
    parts.append(text[cursor:])
    return digest(re.sub(r"\d+", "0", normalized("".join(parts))))


def make_values(language, index, rng):
    ar = language == "ar" or (language == "mixed" and index % 2 == 0)
    ordinal = 300000 + index
    variant = (index // 10) % 18
    if language == "ar":
        tone = ("واضحة", "لطيفة", "رسمية", "مهنية", "هادئة", "مباشرة")[variant % 6]
        edit_format = ("جملة واحدة", "فقرتين قصيرتين", "نقاط مختصرة")[variant // 6]
    else:
        tone = ("concise", "gentle", "formal", "professional", "calm", "direct")[variant % 6]
        edit_format = ("one sentence", "two short paragraphs", "a short list")[variant // 6]
    return {
        "person": rng.choice(NAMES_AR if ar else NAMES_EN),
        "email": f"lab{ordinal}@support-lab.invalid",
        "phone": f"+1 212-555-{100 + index % 100:04d}",
        "address": (f"وحدة {index % 60 + 1}، طريق المختبر الشمالي"
                    if ar else f"Unit {index % 60 + 1}, North Laboratory Lane"),
        "ref": f"LAB-{ordinal}",
        "new_ref": f"LAB-{ordinal + 50000}",
        "financial": f"0000 0000 0000 {8000 + index % 1000:04d}",
        "price": str(37 + index % 270),
        "days": str(2 + index % 6),
        "product": rng.choice(PRODUCTS_AR if ar else PRODUCTS_EN),
        "tone": tone,
        "edit_format": edit_format,
    }


def render_example(pattern, values):
    text, spans = "", []
    for prefix, field, _, _ in Formatter().parse(pattern):
        text += prefix
        if field is None:
            continue
        start = len(text)
        value = values[field]
        text += value
        if field in FIELD_TYPES:
            spans.append(Span(start, len(text), FIELD_TYPES[field], value))
    return text, spans_as_mentions(text, validate_spans(text, tuple(spans)))


def synthetic_items():
    rng, rows, index = random.Random(SEED), [], 0
    for language, partitions in FAMILIES.items():
        for split, families in partitions.items():
            count = 180 if split == "train" else 20
            for extent in range(count):
                family_index = extent % len(families)
                pattern = families[family_index]
                text, spans = render_example(pattern, make_values(language, index, rng))
                family = f"fictional/{language}/{split}/{family_index:02d}"
                rows.append({
                    "id": f"fictional-{index:04d}", "language": language, "split": split,
                    "source": "project_fictional_templates", "source_family": family,
                    "template_family": digest(pattern), "text": text, "mentions": spans,
                })
                index += 1
    return rows


def bounded_windows(text, annotations, label_map, background):
    # Never split a source annotation. Start with whole text, then sentence windows.
    boundaries = {0, len(text)}
    for match in re.finditer(r"(?<=[.!?؟؛])\s+|\n+", text):
        edge = match.end()
        if all(not start < edge < end for start, end, _ in annotations):
            boundaries.add(edge)
    edges = sorted(boundaries)
    windows = [(0, len(text))] + list(zip(edges, edges[1:]))
    for left, right in dict.fromkeys(windows):
        raw = text[left:right]
        start = left + (len(raw) - len(raw.lstrip()))
        stop = right - (len(raw) - len(raw.rstrip()))
        if start >= stop:
            continue
        contained = [item for item in annotations if start < item[1] and item[0] < stop]
        if any(s < start or e > stop or (label not in label_map and label not in background) for s, e, label in contained):
            continue
        window = text[start:stop]
        spans = tuple(
            Span(s - start, e - start, label_map[label], text[s:e])
            for s, e, label in contained if label in label_map
        )
        if spans:
            yield window, spans


def choose_public_window(text, annotations, source, tokenizer):
    spec = SOURCES[source]
    mapped = dict(spec["map"])
    background = {"company", "date", "time"} if spec["language"] == "en" else set()
    for window, spans in bounded_windows(text, annotations, mapped, background):
        if len(tokenizer.encode(window, add_special_tokens=False)) > 512:
            continue
        try:
            checked = validate_spans(window, spans)
            mentions = spans_as_mentions(window, checked)
            # Check the full assistant-response token budget in both prompt modes.
            encode_views(tokenizer, window, mentions)
        except ValueError:
            continue
        return window, mentions
    return None


def encode_views(tokenizer, text, mentions):
    candidates = spans_as_mentions(text, candidate_spans(text))
    return (
        extraction_example(tokenizer, text, mentions),
        extraction_example(tokenizer, text, mentions, rule_candidates=candidates),
    )


def collect_public(iterator, source, tokenizer, revision, seen_text, seen_groups, scan_limit=30000):
    spec = SOURCES[source]
    counts, rejects = Counter(), Counter()
    rows = []
    wanted = {"train": PUBLIC_TRAIN, "dev": PUBLIC_DEV}
    for index, record in enumerate(iterator):
        if index >= scan_limit:
            break
        counts["scanned"] += 1
        if spec["language"] == "en" and str(record.get("language", "")).strip().casefold() != "english":
            continue
        try:
            text = record[spec["text"]]
            spans = parse_source_spans(text, record[spec["spans"]])
        except (ValueError, KeyError, TypeError):
            rejects["malformed_source"] += 1
            continue
        if any(left[1] > right[0] for left,right in zip(spans,spans[1:])):
            rejects["overlapping_source"] += 1
            continue
        group = template_key(text, spans)
        if group in seen_groups:
            rejects["duplicate_document_template"] += 1
            continue
        split = "dev" if int(group[:8], 16) % 100 < 20 else "train"
        if counts[split] >= wanted[split]:
            continue
        chosen = choose_public_window(text, spans, source, tokenizer)
        if chosen is None:
            rejects["no_eligible_window"] += 1
            continue
        window, mentions = chosen
        key = digest(normalized(window))
        if key in seen_text:
            rejects["duplicate_window"] += 1
            continue
        seen_groups.add(group)
        seen_text.add(key)
        counts[split] += 1
        rows.append({
            "id": "public-" + group[:20],
            "language": spec["language"], "split": split, "source": source, "source_revision": revision,
            "source_family": group, "template_family": group,
            "source_document_sha256": digest(text), "source_window_sha256": digest(window),
            "text": window, "mentions": mentions,
        })
        if all(counts[key] >= wanted[key] for key in SPLITS):
            break
    return rows, {"source": source, "counts": dict(counts), "excluded": dict(rejects), "requested": wanted}


def review_sample(rows, count=100):
    buckets = {}
    for row in rows:
        labels = sorted({s["type"] for s in row["mentions"]}) or ["NONE"]
        for label in labels:
            buckets.setdefault((row["language"], label), []).append(row)
    rng, chosen = random.Random(SEED + 1), {}
    for bucket in buckets.values():
        rng.shuffle(bucket)
    while len(chosen) < min(len(rows), count):
        before = len(chosen)
        for key in sorted(buckets):
            bucket = buckets[key]
            while bucket and bucket[-1]["id"] in chosen:
                bucket.pop()
            if bucket:
                item = bucket.pop()
                chosen[item["id"]] = item
            if len(chosen) >= count:
                break
        if len(chosen) == before:
            break
    return list(chosen.values())


def summarize(rows):
    item_counts = Counter((row["split"], row["language"]) for row in rows)
    entity_counts = Counter((row["split"], item["type"]) for row in rows for item in row["mentions"])
    return {
        "unique_items": len(rows),
        "training_items": sum(row["split"] == "train" for row in rows),
        "development_items": sum(row["split"] == "dev" for row in rows),
        "training_views": 2 * sum(row["split"] == "train" for row in rows),
        "item_counts": {f"{a}/{b}": count for (a, b), count in sorted(item_counts.items())},
        "entity_counts": {f"{a}/{b}": count for (a, b), count in sorted(entity_counts.items())},
    }
