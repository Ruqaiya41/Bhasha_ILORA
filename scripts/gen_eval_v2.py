"""Generate a clean, species-disjoint, non-duplicate benchmark (eval_queries.json + eval_test.json)."""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

REPO_DIR = Path(__file__).resolve().parent.parent
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

from src.bhasha_ilora.config import CHUNKS_PATH, EVAL_QUERIES_PATH, EVAL_TEST_PATH  # noqa: E402

random.seed(20261217)

# Handcrafted colloquial & regional-name queries (no Latin binomials, no English common names in Indic)
COLLOQUIAL_QUERIES: list[tuple[str, str, str]] = [
    # Hindi (hi)
    ("hi", "खेतों और खाली जमीन में तेजी से फैलने वाला गाजर घास खरपतवार", "Parthenium hysterophorus L."),
    ("hi", "जंगलों में फैलने वाली कांटेदार झाड़ी जिसमें रंग-बिरंगे फूल आते हैं", "Lantana camara L."),
    ("hi", "तालाब और नदियों में पानी की सतह पर फैलने वाली जलकुंभी", "Eichhornia crassipes (Mart.) Solms"),
    ("hi", "सूखे इलाकों में ईंधन और लकड़ी के लिए उगने वाला विलायती बबूल", "Prosopis juliflora (Sw.) DC."),
    ("hi", "छूने पर पत्तियां बंद होने वाला कांटेदार पौधा लाजवंती", "Mimosa pudica L."),
    ("hi", "पीले फूलों वाला कांटेदार औषधीय खरपतवार सत्यानाशी", "Argemone mexicana L."),
    ("hi", "चारा और हरी खाद के लिए लगाया जाने वाला सुबबूल का पेड़", "Leucaena leucocephala (Lam.) de Wit"),
    ("hi", "सड़क किनारे और दलदली जमीन में उगने वाली बेशरम झाड़ी", "Ipomoea carnea Jacq."),
    ("hi", "अरबी या कचालू का पौधा जो भोजन और औषधि में काम आता है", "Colocasia esculenta (L.) Schott"),
    ("hi", "जंगली भिंडी जो पश्चिमी घाट और कई राज्यों में पाई जाती है", "Abelmoschus manihot (L.) Medik."),
    # Marathi (mr)
    ("mr", "जंगलात पसरणारी काटेरी घाणेरी झुडूप", "Lantana camara L."),
    ("mr", "शेतात आणि मोकळ्या जागेत पसरणारे गाजर गवत तण", "Parthenium hysterophorus L."),
    ("mr", "तलाव आणि नद्यांमध्ये वेगाने वाढणारी जलपर्णी", "Eichhornia crassipes (Mart.) Solms"),
    ("mr", "चारा आणि लाकडासाठी लावलेले सुबाभूळ झाड", "Leucaena leucocephala (Lam.) de Wit"),
    ("mr", "लाजाळू वनस्पती जी स्पर्श केल्यावर पाने मिटते", "Mimosa pudica L."),
    ("mr", "अळूची पाने आणि कंद ज्याचा वापर अन्न म्हणून केला जातो", "Colocasia esculenta (L.) Schott"),
    # Tamil (ta)
    ("ta", "தண்ணீரில் வேகமாக வளரும் ஆகாயத்தாமரை களைச்செடி", "Eichhornia crassipes (Mart.) Solms"),
    ("ta", "வறண்ட பகுதிகளில் விறகுக்காக வளரும் சீமை கருவேலம் மரம்", "Prosopis juliflora (Sw.) DC."),
    ("ta", "தொட்டால் வாடி செடி இந்தியாவில் பரவும் தாவரம்", "Mimosa pudica L."),
    ("ta", "உணவுக்காகப் பயன்படும் சேம்பு தாவரம்", "Colocasia esculenta (L.) Schott"),
    ("ta", "காடுகளில் பரவும் முட்கள் கொண்ட உண்ணிச்செடி புதர்", "Lantana camara L."),
    # Telugu (te)
    ("te", "పొడి ప్రాంతాల్లో వంటచెరకు కోసం పెరిగే సర్కారు తుమ్మ చెట్టు", "Prosopis juliflora (Sw.) DC."),
    ("te", "పంట పొలాల్లో వ్యాపించే వయ్యారి భామ కలుపు మొక్క", "Parthenium hysterophorus L."),
    ("te", "నీటిలో వేగంగా పెరిగే గుర్రపుడెక్క కలుపు మొక్క", "Eichhornia crassipes (Mart.) Solms"),
    ("te", "ముట్టుకుంటే ముడుచుకునే అత్తిపత్తి మొక్క", "Mimosa pudica L."),
    ("te", "పసుపు పూలు మరియు ముళ్ళు కలిగి ఉన్న బ్రహ్మదండి మొక్క", "Argemone mexicana L."),
    # Bengali (bn)
    ("bn", "পুকুর এবং জলাশয়ে ছড়িয়ে পড়া কচুরিপানা আগাছা", "Eichhornia crassipes (Mart.) Solms"),
    ("bn", "গাছের উপর জড়িয়ে ওঠা আসাম লতা বা রিফিউজি লতা", "Mikania micrantha Kunth"),
    ("bn", "স্পর্শ করলে পাতা বুজে যায় এমন লজ্জাবতী গাছ", "Mimosa pudica L."),
    ("bn", "হলুদ ফুলওয়ালা কাঁটাযুক্ত ভেষজ আগাছা শিয়ালকাঁটা", "Argemone mexicana L."),
    ("bn", "খাবার হিসেবে ব্যবহৃত কচু বা কচু শাক উদ্ভিদ", "Colocasia esculenta (L.) Schott"),
    # Kannada (kn)
    ("kn", "ಮುಟ್ಟಿದರೆ ಎಲೆ ಮುಚ್ಚುವ ಮುಳ್ಳಿನ ಸಸ್ಯ", "Mimosa pudica L."),
    ("kn", "ನೀರಿನಲ್ಲಿ ವೇಗವಾಗಿ ಬೆಳೆಯುವ ಅಂತರಗಂಗೆ ಕಳೆ ಸಸ್ಯ", "Eichhornia crassipes (Mart.) Solms"),
    ("kn", "ಆಹಾರಕ್ಕಾಗಿ ಬಳಸುವ ಕೆಸುವಿನ ಸಸ್ಯ", "Colocasia esculenta (L.) Schott"),
    ("kn", "ಒಣ ಪ್ರದೇಶದಲ್ಲಿ ಸೌದೆಗಾಗಿ ಬೆಳೆಯುವ ಬಳ್ಳಾರಿ ಜಾಲಿ ಮರ", "Prosopis juliflora (Sw.) DC."),
    # Malayalam (ml)
    ("ml", "കേരളത്തിൽ കാണപ്പെടുന്ന കമ്മ്യൂണിസ്റ്റ് പച്ച", "Chromolaena odorata (L.) R.M.King & H.Rob."),
    ("ml", "കേരളത്തിലെ ജലാശയങ്ങളിൽ വളരുന്ന കുളവാഴ കള", "Eichhornia crassipes (Mart.) Solms"),
    ("ml", "തൊട്ടാൽ വാടുന്ന മുള്ളുകളുള്ള തൊട്ടാവാടി ചെടി", "Mimosa pudica L."),
    ("ml", "ഭക്ഷണത്തിനായി ഉപയോഗിക്കുന്ന ചേമ്പ് സസ്യം", "Colocasia esculenta (L.) Schott"),
    # Gujarati (gu) & Punjabi (pa) - clean scripts, zero mixed-script characters
    ("gu", "ખેતરોમાં ફેલાતું ગાજર ઘાસ નીંદણ", "Parthenium hysterophorus L."),
    ("gu", "પાણીમાં ઝડપથી ફેલાતી જળકુંભી વનસ્પતિ", "Eichhornia crassipes (Mart.) Solms"),
    ("pa", "ਖੇਤਾਂ ਵਿੱਚ ਫੈਲਣ ਵਾਲੀ ਗਾਜਰ ਘਾਹ ਬੂਟੀ", "Parthenium hysterophorus L."),
    ("pa", "ਛੱਪੜਾਂ ਅਤੇ ਪਾਣੀ ਵਿੱਚ ਫੈਲਣ ਵਾਲੀ ਜਲਕੁੰਭੀ", "Eichhornia crassipes (Mart.) Solms"),
    # English descriptive (no Latin binomials, no English common names)
    ("en", "Prickly yellow-flowered weed from Mexico with medicinal oil across 21 states", "Argemone mexicana L."),
    ("en", "Sensitive perennial herb from South America whose leaves fold inward when touched", "Mimosa pudica L."),
    ("en", "Climbing vine from tropical America smothering moist forests in Assam and Northeast India", "Mikania micrantha Kunth"),
    ("en", "Fast-growing Australian tree planted for pulpwood, timber, and erosion control", "Acacia auriculiformis Benth."),
    ("en", "Edible wild relative of okra native to Western Ghats used for gum and fibre", "Abelmoschus manihot (L.) Medik."),
    ("en", "Cultivated starchy monocot tuber plant recorded across 30 Indian states", "Colocasia esculenta (L.) Schott"),
    ("en", "Floating aquatic plant from Brazil used for wastewater pollution control and baskets", "Eichhornia crassipes (Mart.) Solms"),
    ("en", "Thorny dryland tree from Mexico valued for fuelwood, charcoal, fodder, and honey", "Prosopis juliflora (Sw.) DC."),
    ("en", "Agroforestry tree from Mexico planted widely for fodder, green manure, and soil conservation", "Leucaena leucocephala (Lam.) de Wit"),
    ("en", "Aromatic annual weed from tropical America used in medicine and invertebrate poison", "Ageratum conyzoides (L.) L."),
    ("en", "Perennial shrub from tropical America with ornamental use and vertebrate poison in 32 states", "Lantana camara L."),
    ("en", "Allergenic herb from tropical America used in traditional medicine and pesticide in 24 states", "Parthenium hysterophorus L."),
]

OUT_OF_SCOPE: list[tuple[str, str, str]] = [
    ("en", "Cultivation guide for Alphonso mango orchards in Ratnagiri", "near_domain_plant"),
    ("en", "Wheat rust fungal disease symptoms in Haryana", "agronomy"),
    ("en", "Hybrid tomato seed varieties for Kharif season", "agronomy"),
    ("en", "Rose pruning and grafting tips for home gardens", "near_domain_plant"),
    ("en", "Coconut palm rhinoceros beetle pest symptoms", "agronomy"),
    ("en", "Saffron cultivation soil requirements in Pampore Kashmir", "agronomy"),
    ("en", "Tea estate shade tree pruning schedule in Darjeeling", "agronomy"),
    ("en", "Cardamom mosaic virus transmission in Idukki", "agronomy"),
    ("en", "Bengal tiger population census in Sundarbans", "wildlife"),
    ("en", "Indian elephant migration corridors in Nilgiris", "wildlife"),
    ("en", "Snow leopard conservation status in Ladakh", "wildlife"),
    ("en", "Olive ridley sea turtle nesting beaches in Odisha", "wildlife"),
    ("en", "Great Indian bustard habitat in Thar desert", "wildlife"),
    ("en", "Giant sequoia redwood trees in California national parks", "foreign_flora"),
    ("en", "Kudzu vine invasion across southeastern United States", "foreign_flora"),
    ("en", "Baobab tree ecology in Madagascar savannahs", "foreign_flora"),
    ("en", "How to control Parthenium using glyphosate herbicide", "control_howto"),
    ("en", "How can I remove Water Hyacinth mechanically from a pond", "control_howto"),
    ("hi", "गाजर घास को नष्ट करने के लिए कौन सा खरपतवारनाशी छिड़कें", "control_howto"),
    ("mr", "घाणेरी तण कसे नष्ट करावे याचे उपाय सांगा", "control_howto"),
    ("ta", "பார்த்தீனியம் செடியை கட்டுப்படுத்தும் வழிமுறைகள்", "control_howto"),
    ("te", "వయ్యారి భామ కలుపును ఎలా నియంత్రించాలి", "control_howto"),
    ("en", "What is the current share price of Reliance Industries", "off_topic"),
    ("en", "Best laptop under 50000 rupees for engineering students", "off_topic"),
    ("en", "How to file ITR-1 income tax return online in India", "off_topic"),
    ("en", "Train schedule from Mumbai CSMT to Pune Junction", "off_topic"),
    ("en", "How to treat dengue fever and low platelets", "off_topic"),
    ("en", "Python pandas dataframe merge syntax example", "off_topic"),
    ("hi", "भारत की राजधानी क्या है और प्रधानमंत्री कौन हैं", "off_topic"),
    ("hi", "किसान सम्मान निधि योजना का पैसा कैसे चेक करें", "off_topic"),
    ("hi", "दिल्ली से मुंबई जाने वाली राजधानी एक्सप्रेस का समय", "off_topic"),
    ("hi", "बुखार और खांसी के लिए कौन सी दवा लेनी चाहिए", "off_topic"),
    ("mr", "पुणे आणि मुंबई दरम्यान पावसाचा अंदाज काय आहे", "off_topic"),
    ("mr", "सोन्याचा आजचा भाव मुंबई बाजारपेठेत किती आहे", "off_topic"),
    ("ta", "சென்னை வானிலை அறிக்கை மற்றும் மழை நிலவரம்", "off_topic"),
    ("ta", "தமிழ்நாடு மின்சார வாரியம் ஆன்லைன் கட்டணம் செலுத்துவது எப்படி", "off_topic"),
    ("te", "హైదరాబాద్ నుండి విజయవాడకు బస్సు టికెట్ ధర ఎంత", "off_topic"),
    ("te", "భారత క్రికెట్ జట్టు తదుపరి మ్యాచ్ ఎప్పుడు", "off_topic"),
    ("bn", "কলকাতার আজকের আবহাওয়া এবং তাপমাত্রা কত", "off_topic"),
    ("bn", "ভারতীয় রেলের টিকিট বাতিল করার নিয়ম কী", "off_topic"),
    ("kn", "ಬೆಂಗಳೂರು ನಗರದ ಇಂದಿನ ಹವಾಮಾನ ವರದಿ", "off_topic"),
    ("kn", "ಕರ್ನಾಟಕದಲ್ಲಿ ಹೊಸ ಉದ್ಯೋಗಾವಕಾಶಗಳ ಮಾಹಿತಿ", "off_topic"),
    ("ml", "കൊച്ചി മെട്രോ സമയവും ടിക്കറ്റ് നിരക്കുകളും", "off_topic"),
    ("ml", "കേരളത്തിലെ സ്വർണ്ണവില ഇന്ന് എത്രയാണ്", "off_topic"),
    ("gu", "અમદાવાદમાં આજનું હવામાન અને તાપમાન કેટલું છે", "off_topic"),
    ("pa", "ਅੰਮ੍ਰਿਤਸਰ ਤੋਂ ਦਿੱਲੀ ਲਈ ਰੇਲ ਗੱਡੀ ਦਾ ਸਮਾਂ", "off_topic"),
    ("en", "lntna cmra invsv shrb mahrashtra", "adversarial_typo"),
    ("hi", "bina kisi plant ka naam liye mobile recharge kaise kare", "adversarial_hinglish_offtopic"),
    ("en", "asdfghjkl qwerty zxcvbnm 1234567890", "adversarial_gibberish"),
    ("en", "!!! ??? --- ...", "adversarial_punctuation"),
    ("en", "water hyacinth on Mars crater colony", "adversarial_nonsense"),
]


def _extract_ecoregions(chunk: dict) -> list[str]:
    for line in chunk.get("text", "").splitlines():
        if line.startswith("Ecoregions:"):
            return [e.strip() for e in line[len("Ecoregions:") :].split(",") if e.strip()]
    return []


def main() -> None:
    chunks = json.loads(CHUNKS_PATH.read_text(encoding="utf-8"))
    by_sp = {c["species"]: c for c in chunks}

    colloquial_species = {sp for _, _, sp in COLLOQUIAL_QUERIES if sp in by_sp}
    # Select 90+ additional species with rich distinguishing attributes (vernacular, ecoregions, native range, uses, states)
    rich_pool = [
        c for c in chunks
        if c["species"] not in colloquial_species
        and c.get("states")
        and c.get("economic_uses")
        and c.get("native_range")
        and c.get("vernacular_name")
        and _extract_ecoregions(c)
    ]
    random.shuffle(rich_pool)
    selected_extra = rich_pool[:92]
    all_species = sorted(colloquial_species) + [c["species"] for c in selected_extra]

    # Strict 50/50 species-DISJOINT split
    random.shuffle(all_species)
    mid = len(all_species) // 2
    dev_species = set(all_species[:mid])
    test_species = set(all_species[mid:])
    assert not (dev_species & test_species)

    in_scope: list[dict] = []
    seen_queries: set[str] = set()

    def _add(item: dict) -> None:
        q = item["query"].strip()
        if q not in seen_queries:
            seen_queries.add(q)
            in_scope.append(item)

    for lang, q_text, sp in COLLOQUIAL_QUERIES:
        if sp in by_sp:
            _add({
                "lang": lang,
                "query_type": "colloquial_name",
                "query": q_text,
                "expected_species": sp,
                "state_filter": "All India",
                "split": "dev" if sp in dev_species else "test",
            })

    # Add 2 distinguishing queries per extra species (vernacular/habitat + native_range/ecoregion/uses)
    for idx, c in enumerate(selected_extra):
        sp = c["species"]
        split = "dev" if sp in dev_species else "test"
        vern = c.get("vernacular_name", "").split(";")[0].split(",")[0].strip()
        nr = c.get("native_range", "")
        ecos = ", ".join(_extract_ecoregions(c)[:2])
        uses = ", ".join(c.get("economic_uses", [])[:4]).lower()
        sts = ", ".join(c.get("states", [])[:4])
        habit = (c.get("growth_habit") or "plant").lower().replace(";", " or ")
        status = (c.get("invasion_status") or "alien").lower()

        if vern:
            _add({
                "lang": "en",
                "query_type": "colloquial_name",
                "query": f"Indian plant locally known as {vern}, a {status} {habit} found in {sts}",
                "expected_species": sp,
                "state_filter": "All India",
                "split": split,
            })

        _add({
            "lang": "en",
            "query_type": "habitat_use",
            "query": f"{status.capitalize()} {habit} from {nr} occurring in {ecos} ({sts}), used for {uses}",
            "expected_species": sp,
            "state_filter": "All India",
            "split": split,
        })

    random.shuffle(OUT_OF_SCOPE)
    out_items: list[dict] = []
    for idx, (lang, q_text, qtype) in enumerate(OUT_OF_SCOPE):
        out_items.append({
            "lang": lang,
            "query_type": qtype,
            "query": q_text,
            "expected_species": "OUT_OF_SCOPE",
            "state_filter": "All India",
            "split": "dev" if idx % 2 == 0 else "test",
        })

    all_queries = in_scope + out_items
    for idx, item in enumerate(all_queries, 1):
        item["id"] = idx

    EVAL_QUERIES_PATH.write_text(json.dumps(all_queries, indent=2, ensure_ascii=False), encoding="utf-8")
    test_only = [q for q in all_queries if q["split"] == "test"]
    EVAL_TEST_PATH.write_text(json.dumps(test_only, indent=2, ensure_ascii=False), encoding="utf-8")

    print(
        f"Generated {len(all_queries)} unique queries ({len(in_scope)} in-scope over {len(all_species)} species, "
        f"{len(out_items)} out-of-scope). Dev={len(all_queries) - len(test_only)}, Test={len(test_only)}."
    )


if __name__ == "__main__":
    main()
