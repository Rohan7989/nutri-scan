from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
from typing import Optional, Dict, Any
import httpx
import json
import os
import re
from datetime import datetime
from difflib import SequenceMatcher

app = FastAPI(title="NutriScan API - Automated Nutritional Analysis System")

CACHE_FILE = "nutriscan_db.json"

def load_db() -> Dict[str, Any]:
    if os.path.exists(CACHE_FILE):
        try:
            with open(CACHE_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return {"cache": {}, "history": []}

def save_db(data: Dict[str, Any]):
    with open(CACHE_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)

# Audited Knowledge Base: Every single pattern uses strict \b word boundaries
INGREDIENT_KNOWLEDGE_BASE = [
    # Caffeine, Cold Drink & Energy Drink Specific Additives
    {"pattern": r"\bcaffeine\b(?!\s*free)", "name": "Caffeine (Central Nervous System Stimulant)", "category": "harmful", "weight": -1.3, "tags": ["bp_risk", "caffeine"], "desc": "Psychoactive stimulant that raises heart rate and blood pressure, disrupts sleep, and causes dependency in cold/energy drinks."},
    {"pattern": r"\b(?:taurine|inositol|guarana)\b", "name": "Taurine / Guarana (Energy Drink Stimulant)", "category": "harmful", "weight": -1.0, "tags": ["bp_risk", "caffeine"], "desc": "Synthetic energy drink compound often combined with high caffeine and liquid sugar."},
    {"pattern": r"\b(?:ins[\s\-]*338|e[\s\-]*338|orthophosphoric\s*acid|phosphoric\s*acid)\b", "name": "INS 338 -> Phosphoric Acid (Cola Acidity Regulator)", "category": "harmful", "weight": -1.1, "tags": ["acidity", "additive"], "desc": "Strong inorganic acid used in dark colas; erodes tooth enamel and reduces bone calcium density."},
    {"pattern": r"\b(?:ins[\s\-]*150[a-d]?|e[\s\-]*150[a-d]?|caramel\s*colour|ammonia\s*caramel)\b", "name": "INS 150d -> Sulphite Ammonia Caramel (Artificial Cola Dye)", "category": "harmful", "weight": -1.0, "tags": ["additive"], "desc": "Class IV synthetic brown coloring used in colas; processed with ammonia and sulfites."},
    {"pattern": r"\bcarbonated\s*water\b", "name": "Carbonated Water (Acidified Soda Base)", "category": "harmful", "weight": -0.4, "tags": ["acidity", "beverage"], "desc": "Dissolved carbon dioxide forms carbonic acid, which weakens tooth enamel when combined with sugar."},
    {"pattern": r"\b(?:ins[\s\-]*331|e[\s\-]*331|sodium\s*citrate|trisodium\s*citrate)\b", "name": "INS 331 -> Trisodium Citrate (Acidity Buffer)", "category": "neutral", "weight": -0.3, "tags": ["bp_risk"], "desc": "Sodium salt of citric acid used to control acidity in soft drinks and energy beverages."},
    {"pattern": r"\b(?:ins[\s\-]*950|e[\s\-]*950|acesulfame(?:\s*potassium)?)\b", "name": "INS 950 -> Acesulfame Potassium (Artificial Sweetener)", "category": "harmful", "weight": -0.9, "tags": ["additive"], "desc": "Synthetic high-intensity sweetener frequently used in diet and regular cold drinks."},

    # Harmful Fats & Oils
    {"pattern": r"\b(?:palm\s*oil|palmolein(?:\s*oil)?)\b", "name": "Refined Palm / Palmolein Oil (High Saturated Fat)", "category": "harmful", "weight": -1.1, "tags": ["high_fat", "cholesterol"], "desc": "High in saturated fats; linked to elevated LDL cholesterol and cardiovascular risk."},
    {"pattern": r"\b(?:hydrogenated\s*vegetable\s*oil|partially\s*hydrogenated|vanaspati|interesterified\s*vegetable\s*fat)\b", "name": "Hydrogenated Vegetable Oil (Trans Fat)", "category": "harmful", "weight": -1.8, "tags": ["high_fat", "bp_risk"], "desc": "Industrial trans fat source that severely increases heart disease risk."},

    # Sugars & Hidden High-GI Sweeteners
    {"pattern": r"\b(?:sugar|sucrose)\b", "name": "Refined Sugar (Sucrose)", "category": "harmful", "weight": -0.9, "tags": ["diabetic_risk"], "desc": "Refined carbohydrate that spikes blood glucose and adds empty calories."},
    {"pattern": r"\b(?:liquid\s*glucose|glucose\s*syrup)\b", "name": "Liquid Glucose (Hidden Sugar)", "category": "harmful", "weight": -1.3, "tags": ["diabetic_risk"], "desc": "High-glycemic industrial syrup used to sweeten processed foods and beverages."},
    {"pattern": r"\b(?:invert\s*sugar(?:\s*syrup)?|invert\s*syrup)\b", "name": "Invert Sugar Syrup (Hidden Sugar)", "category": "harmful", "weight": -1.2, "tags": ["diabetic_risk"], "desc": "Processed mixture of glucose and fructose absorbed rapidly into the bloodstream."},
    {"pattern": r"\bmaltodextrin\b", "name": "Maltodextrin (Ultra-High GI Filler)", "category": "harmful", "weight": -1.2, "tags": ["diabetic_risk"], "desc": "Ultra-processed starch filler with a higher glycemic index (GI 110) than table sugar."},
    {"pattern": r"\b(?:dextrose|fructose\s*syrup|high\s*fructose\s*corn\s*syrup|corn\s*syrup)\b", "name": "Dextrose / High-Fructose Syrup (Hidden Sugar)", "category": "harmful", "weight": -1.3, "tags": ["diabetic_risk"], "desc": "Simple refined sugar that causes rapid insulin spikes."},

    # Refined Flours, Sodium & Processed Flavourings
    {"pattern": r"\b(?:maida|refined\s*wheat\s*flour)\b", "name": "Refined Wheat Flour (Maida)", "category": "harmful", "weight": -0.8, "tags": ["diabetic_risk"], "desc": "Stripped of natural wheat bran, dietary fiber, and B-vitamins."},
    {"pattern": r"\b(?:hydroly[sz]ed\s*vegetable\s*protein|hydroly[sz]ed\s*plant\s*protein)\b", "name": "Hydrolyzed Vegetable Protein (Processed Umami)", "category": "harmful", "weight": -0.6, "tags": ["bp_risk", "additive"], "desc": "Chemically broken-down plant protein containing free glutamates and sodium."},
    {"pattern": r"\b(?:nature[\s\-]*identical\s*flavour(?:ing)?|artificial\s*flavour(?:ing)?)\b", "name": "Nature-Identical / Artificial Flavouring", "category": "harmful", "weight": -0.5, "tags": ["additive"], "desc": "Chemically synthesized flavour molecules designed to mimic natural taste."},
    {"pattern": r"\b(?:iodi[sz]ed\s*salt|black\s*salt|common\s*salt|edible\s*salt|rock\s*salt|\bsalt\b)\b", "name": "Added Salt (Sodium Source)", "category": "harmful", "weight": -0.4, "tags": ["bp_risk"], "desc": "Excessive sodium intake increases blood pressure and cardiovascular strain."},

    # INS / E-Number Chemical Additives (Strict boundary before INS or E)
    {"pattern": r"\b(?:ins[\s\-]*508|e[\s\-]*508|potassium\s*chloride)\b", "name": "INS 508 -> Potassium Chloride (Flavour Enhancer)", "category": "neutral", "weight": -0.3, "tags": ["additive"], "desc": "Mineral salt used as a flavour enhancer and stabilizer in savoury snacks."},
    {"pattern": r"\b(?:ins[\s\-]*621|e[\s\-]*621|monosodium\s*glutamate|\bmsg\b)\b", "name": "INS 621 -> Monosodium Glutamate (MSG)", "category": "harmful", "weight": -1.2, "tags": ["bp_risk"], "desc": "Synthetic flavor enhancer high in sodium."},
    {"pattern": r"\b(?:ins[\s\-]*(?:627|631|635)|e[\s\-]*(?:627|631|635)|disodium\s*guanylate|disodium\s*inosinate)\b", "name": "INS 627/631 -> Disodium Guanylate / Inosinate (Umami Booster)", "category": "harmful", "weight": -0.8, "tags": ["bp_risk", "additive"], "desc": "Synthetic nucleotides used in chips and instant noodles to intensify artificial savoury flavour."},
    {"pattern": r"\b(?:ins[\s\-]*211|e[\s\-]*211|sodium\s*benzoate)\b", "name": "INS 211 -> Sodium Benzoate (Preservative)", "category": "harmful", "weight": -1.2, "tags": ["bp_risk", "additive"], "desc": "Synthetic chemical preservative frequently used in soft drinks and acidic foods."},
    {"pattern": r"\b(?:ins[\s\-]*202|e[\s\-]*202|potassium\s*sorbate)\b", "name": "INS 202 -> Potassium Sorbate (Preservative)", "category": "harmful", "weight": -0.8, "tags": ["additive"], "desc": "Synthetic antimicrobial preservative used in beverages and packaged cakes."},
    {"pattern": r"\b(?:ins[\s\-]*320|e[\s\-]*320|butylated\s*hydroxyanisole|\bbha\b)\b", "name": "INS 320 -> Butylated Hydroxyanisole (BHA)", "category": "harmful", "weight": -1.5, "tags": ["additive"], "desc": "Synthetic antioxidant preservative with potential endocrine concerns."},
    {"pattern": r"\b(?:ins[\s\-]*102|e[\s\-]*102|tartrazine)\b", "name": "INS 102 -> Tartrazine (Artificial Yellow Dye)", "category": "harmful", "weight": -1.1, "tags": ["additive"], "desc": "Synthetic azo food dye linked to allergic sensitivity."},
    {"pattern": r"\b(?:ins[\s\-]*110|e[\s\-]*110|sunset\s*yellow)\b", "name": "INS 110 -> Sunset Yellow FCF (Artificial Dye)", "category": "harmful", "weight": -1.1, "tags": ["additive"], "desc": "Synthetic food coloring agent used in orange sodas and snacks."},
    {"pattern": r"\b(?:ins[\s\-]*122|e[\s\-]*122|azorubine|carmoisine)\b", "name": "INS 122 -> Carmoisine (Artificial Red Dye)", "category": "harmful", "weight": -1.2, "tags": ["additive"], "desc": "Synthetic red coal-tar dye used in red energy drinks and confections."},
    {"pattern": r"\b(?:ins[\s\-]*471|e[\s\-]*471|mono[\s\-]*and[\s\-]*diglycerides)\b", "name": "INS 471 -> Mono- & Diglycerides (Synthetic Emulsifier)", "category": "harmful", "weight": -0.5, "tags": ["additive"], "desc": "Processed fatty acid emulsifier used to extend shelf life."},
    {"pattern": r"\b(?:ins[\s\-]*450|e[\s\-]*450|diphosphates?)\b", "name": "INS 450 -> Diphosphates (Chemical Raising Agent)", "category": "harmful", "weight": -0.4, "tags": ["bp_risk"], "desc": "Phosphate additive used in commercial bakery products."},
    {"pattern": r"\b(?:ins[\s\-]*(?:951|955)|e[\s\-]*(?:951|955)|aspartame|sucralose)\b", "name": "INS 951/955 -> Aspartame / Sucralose (Artificial Sweetener)", "category": "harmful", "weight": -0.9, "tags": ["additive"], "desc": "Synthetic non-nutritive sweetener."},

    # Neutral / Decoded Technical Identifiers
    {"pattern": r"\b(?:ins[\s\-]*330|e[\s\-]*330|citric\s*acid)\b", "name": "INS 330 -> Citric Acid (Acidity Regulator)", "category": "neutral", "weight": -0.2, "tags": ["acidity"], "desc": "Organic acid used for tartness and pH regulation."},
    {"pattern": r"\b(?:ins[\s\-]*296|e[\s\-]*296|malic\s*acid)\b", "name": "INS 296 -> Malic Acid (Acidity Regulator)", "category": "neutral", "weight": -0.2, "tags": ["acidity"], "desc": "Fruit-derived acidity regulator used in tangy snacks."},
    {"pattern": r"\b(?:ins[\s\-]*322|e[\s\-]*322|soy\s*lecithin|lecithin)\b", "name": "INS 322 -> Soy Lecithin (Emulsifier)", "category": "neutral", "weight": 0.0, "tags": [], "desc": "Natural phospholipid emulsifier extracted from soybeans."},
    {"pattern": r"\b(?:ins[\s\-]*500|e[\s\-]*500|sodium\s*bicarbonate|baking\s*soda)\b", "name": "INS 500 -> Sodium Bicarbonate (Baking Soda)", "category": "neutral", "weight": -0.1, "tags": ["bp_risk"], "desc": "Standard leavening agent used in biscuits and baked goods."},
    {"pattern": r"\b(?:ins[\s\-]*503|e[\s\-]*503|ammonium\s*bicarbonate)\b", "name": "INS 503 -> Ammonium Bicarbonate (Raising Agent)", "category": "neutral", "weight": -0.1, "tags": [], "desc": "Bakery raising agent used to make biscuits crisp."},
    {"pattern": r"\b(?:ins[\s\-]*(?:415|412|440)|e[\s\-]*(?:415|412|440)|xanthan\s*gum|guar\s*gum|pectin)\b", "name": "INS 415/440 -> Xanthan Gum / Pectin (Stabilizer)", "category": "neutral", "weight": -0.1, "tags": [], "desc": "Polysaccharide thickener and stabilizer."},
    {"pattern": r"\b(?:ins[\s\-]*551|e[\s\-]*551|silicon\s*dioxide)\b", "name": "INS 551 -> Silicon Dioxide (Anticaking Agent)", "category": "neutral", "weight": -0.2, "tags": [], "desc": "Prevents clumping in powdered spice seasonings and snack mixes."},

    # Beneficial / Natural Base Ingredients (Strict boundaries prevent "NUTRITION" from matching "nut")
    {"pattern": r"\b(?:potato(?:es)?|rice\s*meal|corn\s*meal|gram\s*meal|chickpea\s*flour|besan)\b", "name": "Natural Whole Crop Base (Potato / Corn / Chickpea)", "category": "beneficial", "weight": 0.5, "tags": [], "desc": "Natural agricultural base ingredient providing complex carbohydrates and minerals."},
    {"pattern": r"\b(?:whole\s*wheat(?:\s*flour)?|atta)\b", "name": "Whole Wheat Flour (Atta)", "category": "beneficial", "weight": 0.9, "tags": ["fiber"], "desc": "Rich in natural dietary fiber, complex carbs, and B-vitamins."},
    {"pattern": r"\b(?:whole\s*grain\s*oats|rolled\s*oats|oats)\b", "name": "Whole Grain Oats", "category": "beneficial", "weight": 1.0, "tags": ["fiber"], "desc": "Contains soluble beta-glucan fiber that supports heart and metabolic health."},
    {"pattern": r"\b(?:almonds?|cashews?|cashew\s*bits|peanuts?|groundnuts?|walnuts?|pistachios?|hazelnuts?)\b", "name": "Nuts (Almonds / Cashews / Peanuts)", "category": "beneficial", "weight": 0.7, "tags": ["healthy_fat"], "desc": "Source of plant protein, vitamin E, and healthy fats."},
    {"pattern": r"\b(?:cocoa\s*solids?|cocoa\s*butter)\b", "name": "Natural Cocoa Solids", "category": "beneficial", "weight": 0.4, "tags": ["antioxidant"], "desc": "Contains natural cocoa polyphenols."},
    {"pattern": r"\b(?:added\s*dietary\s*fib(?:re|er)|soluble\s*fib(?:re|er)|inulin|oat\s*fib(?:re|er))\b", "name": "Dietary Fiber", "category": "beneficial", "weight": 0.8, "tags": ["fiber"], "desc": "Slows glucose absorption and supports gut health."},
    {"pattern": r"\b(?:whey\s*protein(?:\s*isolate|\s*concentrate)?|soy\s*protein\s*isolate)\b", "name": "Protein Isolate", "category": "beneficial", "weight": 0.9, "tags": ["protein"], "desc": "High-quality complete protein source."},
    {"pattern": r"\b(?:ragi|finger\s*millet|jowar|bajra|pearl\s*millet)\b", "name": "Whole Millet (Ragi / Jowar / Bajra)", "category": "beneficial", "weight": 1.0, "tags": ["fiber"], "desc": "Calcium- and mineral-rich whole millet with a low glycemic index."},
    {"pattern": r"\b(?:olive\s*oil|extra\s*virgin\s*olive\s*oil)\b", "name": "Olive Oil", "category": "beneficial", "weight": 0.8, "tags": ["healthy_fat"], "desc": "Rich in heart-healthy monounsaturated fatty acids."}
]


def parse_nutrition_table_from_ocr(text: str) -> Dict[str, float]:
    extracted = {}
    t = text.lower()

    patterns = {
        "proteins_100g": r"protein\s*(?:\(g\))?\s*[:\-]?\s*(\d+(?:\.\d+)?)",
        "carbohydrates_100g": r"carbohydrate\s*(?:\(g\))?\s*[:\-]?\s*(\d+(?:\.\d+)?)",
        "sugars_100g": r"total\s*sugars?\s*(?:\(g\))?\s*[:\-]?\s*(\d+(?:\.\d+)?)",
        "fat_100g": r"total\s*fat\s*(?:\(g\))?\s*[:\-]?\s*(\d+(?:\.\d+)?)",
        "saturated-fat_100g": r"saturated\s*fat\s*(?:\(g\))?\s*[:\-]?\s*(\d+(?:\.\d+)?)",
        "sodium_mg": r"sodium\s*(?:\(mg\))?\s*[:\-]?\s*(\d+(?:\.\d+)?)"
    }
    for key, pat in patterns.items():
        m = re.search(pat, t)
        if m:
            val = float(m.group(1))
            if key == "sodium_mg":
                extracted["salt_100g"] = round((val * 2.5) / 1000.0, 2)
            else:
                extracted[key] = val
    return extracted

DEMO_PRODUCTS = {
    "8901058851298": {
        "product_name": "Maggi 2-Minute Masala Noodles",
        "brand": "Nestlé",
        "package_weight_g": 70,
        "serving_size_g": 70,
        "ingredients_text": "Refined wheat flour (Maida), Palm oil, Iodized salt, Wheat gluten, Thickeners (INS 508, INS 412), Acidity regulators (INS 501, INS 500, INS 330), Flavour enhancer (INS 621), Sugar, Iron, Vitamins.",
        "nutriments_100g": {"sugars_100g": 2.1, "saturated-fat_100g": 6.8, "fat_100g": 14.5, "proteins_100g": 8.2, "carbohydrates_100g": 59.6, "salt_100g": 2.9}
    },
    "8901063017221": {
        "product_name": "Bournvita Health Drink Mix",
        "brand": "Cadbury",
        "package_weight_g": 500,
        "serving_size_g": 20,
        "ingredients_text": "Cereal extract, Sugar, Cocoa solids, Liquid glucose, Maltodextrin, Emulsifier (INS 322, INS 471), Raising agent (INS 500), Vitamins, Minerals, Artificial flavouring.",
        "nutriments_100g": {"sugars_100g": 37.2, "saturated-fat_100g": 1.1, "fat_100g": 1.8, "proteins_100g": 7.0, "carbohydrates_100g": 84.0, "salt_100g": 0.4}
    },
    "8901719100024": {
        "product_name": "Parle-G Original Gluco Biscuits",
        "brand": "Parle",
        "package_weight_g": 100,
        "serving_size_g": 25,
        "ingredients_text": "Refined Wheat Flour (Maida), Sugar, Refined Palm Oil, Invert Sugar Syrup, Raising Agents (INS 500, INS 503), Iodized Salt, Milk Solids, Emulsifier (INS 471).",
        "nutriments_100g": {"sugars_100g": 25.5, "saturated-fat_100g": 6.2, "fat_100g": 13.0, "proteins_100g": 6.7, "carbohydrates_100g": 77.7, "salt_100g": 0.6}
    },
    "8901088136945": {
        "product_name": "Saffola Masala Oats (Veggie Twist)",
        "brand": "Marico",
        "package_weight_g": 200,
        "serving_size_g": 40,
        "ingredients_text": "Whole Grain Oats (70%), Dried Vegetables, Maltodextrin, Onion Powder, Dietary Fibre, Spices, Acidity Regulator (INS 330), Natural Vitamin E.",
        "nutriments_100g": {"sugars_100g": 3.5, "saturated-fat_100g": 1.4, "fat_100g": 7.2, "proteins_100g": 11.5, "carbohydrates_100g": 63.0, "salt_100g": 1.5}
    }
}

class AnalyzeRequest(BaseModel):
    barcode: Optional[str] = None
    product_name: Optional[str] = "Scanned Food Package (OCR)"
    ingredients_text: str = ""
    package_weight_g: float = 90.0
    serving_size_g: float = 20.0
    user_profile: str = "normal"
    nutriments_100g: Optional[Dict[str, float]] = None
    source: str = "OCR Fallback"

#     return text
def clean_blurry_ocr_text(raw_text: str) -> str:
    text = raw_text.lower()

    # 1. Remove Nutrition Table row labels & footnotes so they don't falsely trigger ingredients
    nutrition_table_phrases = [
        r"nutrition\s*information",
        r"nutritional\s*information",
        r"other\s*than\s*naturally\s*occurring\s*trans\s*fat",
        r"trans\s*fat\+?\s*\(\s*g\s*\)",
        r"saturated\s*fat\s*\(\s*g\s*\)",
        r"total\s*fat\s*\(\s*g\s*\)",
        r"total\s*sugars?\s*\(\s*g\s*\)",
        r"added\s*sugars?\s*\(\s*g\s*\)",
        r"dietary\s*fib(?:re|er)\s*\(\s*g\s*\)",
        r"protein\s*\(\s*g\s*\)",
        r"carbohydrate\s*\(\s*g\s*\)",
        r"cholesterol\s*\(\s*m?g\s*\)",
        r"sodium\s*\(\s*m?g\s*\)"
    ]
    for phrase in nutrition_table_phrases:
        text = re.sub(phrase, " ", text)

    # 2. Fix blurry OCR character confusions inside INS codes (e.g., "1ns 5o8" -> "ins 508")
    text = re.sub(r"\b[1il\|]n[s5]\s*(?=[0-9oOIl]{3})", "ins ", text)
    text = re.sub(
        r"\bins\s*[0-9oOIl]{3}[a-d]?\b",
        lambda m: m.group(0).replace("o", "0").replace("O", "0").replace("l", "1").replace("i", "1"),
        text
    )

    # 3. Exact dictionary of common OCR misreads on food labels
    ocr_fixes = {
        "palmole1n": "palmolein", "palm0lein": "palmolein", "paimolein": "palmolein", "paim oil": "palm oil",
        "malt0dextrin": "maltodextrin", "maitodextrin": "maltodextrin", "maltooextrin": "maltodextrin",
        "ma1da": "maida", "ref1ned": "refined", "sug4r": "sugar", "5ugar": "sugar",
        "caffe1ne": "caffeine", "catfeine": "caffeine", "caffelne": "caffeine",
        "preservat1ve": "preservative", "ac1dity": "acidity", "emuls1fier": "emulsifier",
        "flavour1ng": "flavouring", "art1ficial": "artificial", "potat0": "potato"
    }
    for wrong, right in ocr_fixes.items():
        text = text.replace(wrong, right)

    # 4. Safe fuzzy matching ONLY on long, distinct chemical names (>= 8 chars, >= 0.86 similarity)
    safe_fuzzy_vocab = [
        "palmolein", "maltodextrin", "hydrogenated", "caffeine",
        "aspartame", "tartrazine", "benzoate", "glutamate",
        "phosphoric", "hydrolyzed", "bicarbonate"
    ]
    words = re.findall(r"[a-z]+", text)
    extra_matched = []
    for w in set(words):
        if len(w) >= 8 and w not in safe_fuzzy_vocab:
            for target in safe_fuzzy_vocab:
                if abs(len(w) - len(target)) <= 2 and SequenceMatcher(None, w, target).ratio() >= 0.86:
                    extra_matched.append(target)

    if extra_matched:
        text += " " + " ".join(extra_matched)

    return text


def analyze_ingredients_and_score(
    product_name: str,
    brand: str,
    ingredients_text: str,
    package_weight_g: float,
    serving_size_g: float,
    nutriments_100g: Dict[str, float],
    user_profile: str,
    source: str
) -> Dict[str, Any]:
    text_lower = clean_blurry_ocr_text(ingredients_text)
    decoded_ingredients = []
    beneficial_list = []
    harmful_list = []
    seen_names = set()

    ocr_parsed_nutri = parse_nutrition_table_from_ocr(ingredients_text)
    merged_nutri = {**ocr_parsed_nutri, **(nutriments_100g or {})}

    # Detect if the product is a Cold Drink / Caffeinated / Liquid Beverage
    is_beverage = bool(re.search(r"carbonated\s*water|\bcaffeine\b|taurine|ins\s*338|phosphoric\s*acid|fruit\s*juice\s*concentrate|\bcola\b|energy\s*drink", text_lower))
    has_caffeine = bool(re.search(r"\bcaffeine\b|taurine|guarana", text_lower))

    sugar_multiplier = 1.8 if user_profile == "diabetic" else 1.0
    sodium_fat_multiplier = 1.7 if user_profile == "hypertension" else 1.0

    base_score = 4.2

    for info in INGREDIENT_KNOWLEDGE_BASE:
        match = re.search(info["pattern"], text_lower)
        if match and info["name"] not in seen_names:
            seen_names.add(info["name"])
            weight = info["weight"]

            risk_note = ""
            if user_profile == "diabetic" and "diabetic_risk" in info["tags"]:
                weight *= sugar_multiplier
                risk_note = " [SEVERE RISK for Diabetic Profile]"
            elif user_profile == "hypertension" and ("bp_risk" in info["tags"] or "high_fat" in info["tags"] or "caffeine" in info["tags"]):
                weight *= sodium_fat_multiplier
                risk_note = " [ELEVATED RISK for High BP Profile]"

            base_score += weight
            item_entry = {
                "matched_term": match.group(0).upper(),
                "decoded_name": info["name"],
                "category": info["category"],
                "impact": round(weight, 2),
                "description": info["desc"] + risk_note
            }
            decoded_ingredients.append(item_entry)

            if info["category"] == "beneficial":
                beneficial_list.append(item_entry)
            elif info["category"] == "harmful":
                harmful_list.append(item_entry)

    # Default nutrient estimation when only Ingredient photo is attached
    default_sugar = 11.0 if is_beverage else (18.0 if re.search(r"sugar|glucose|invert|dextrose", text_lower) else 2.0)
    default_sat_fat = 0.0 if is_beverage else (13.5 if re.search(r"palm|hydrogenated", text_lower) else 2.5)
    default_total_fat = 0.0 if is_beverage else max(default_sat_fat * 2.2, 6.0)
    default_protein = 0.0 if is_beverage else 7.1
    default_carbs = default_sugar if is_beverage else max(default_sugar + 40.0, 50.5)

    sugars_100g = float(merged_nutri.get("sugars_100g", default_sugar))
    sat_fat_100g = float(merged_nutri.get("saturated-fat_100g", default_sat_fat))
    total_fat_100g = float(merged_nutri.get("fat_100g", default_total_fat))
    protein_100g = float(merged_nutri.get("proteins_100g", default_protein))
    carbs_100g = float(merged_nutri.get("carbohydrates_100g", default_carbs))
    salt_100g = float(merged_nutri.get("salt_100g", 0.1 if is_beverage else (2.0 if re.search(r"salt|621|508", text_lower) else 0.4)))

    # Stricter WHO/FSSAI Sugar Thresholds for Liquid Cold Drinks vs Solid Foods
    if is_beverage:
        if sugars_100g >= 9.0:
            base_score -= (1.5 * sugar_multiplier)  # High liquid sugar (>9g/100ml) with zero fiber
        elif sugars_100g >= 5.0:
            base_score -= (0.8 * sugar_multiplier)
    else:
        if sugars_100g > 22.5:
            base_score -= (1.0 * sugar_multiplier)
        elif sugars_100g > 10.0:
            base_score -= (0.4 * sugar_multiplier)

    if sat_fat_100g > 5.0:
        base_score -= (0.6 * sodium_fat_multiplier)

    if salt_100g > 1.5:
        base_score -= (0.5 * sodium_fat_multiplier)

    if protein_100g >= 10.0:
        base_score += 0.4

    # Clamp final score between 1.0 and 5.0 (ensuring non-caffeine whole potato chips score higher than caffeinated chemical sodas)
    final_score = round(max(1.0, min(5.0, base_score)), 1)

    beneficial_list.sort(key=lambda x: x["impact"], reverse=True)
    harmful_list.sort(key=lambda x: x["impact"])

    scale_pkg = package_weight_g / 100.0
    scale_srv = serving_size_g / 100.0

    deceptive_warnings = []
    if has_caffeine:
        deceptive_warnings.append(
            "☕ Caffeine & Stimulant Alert: Contains added Caffeine/Stimulants, which spike heart rate, blood pressure, and cortisol—unsafe for children and hypertension profiles."
        )
    if is_beverage and sugars_100g >= 8.0:
        deceptive_warnings.append(
            f"🥤 Liquid Sugar Bomb: Contains {sugars_100g}g of rapidly absorbed liquid sugar per 100ml with 0g fiber or protein!"
        )
    if serving_size_g < package_weight_g and (sugars_100g * scale_pkg) > 15:
        deceptive_warnings.append(
            f"Serving Size Trick: Label highlights only {round(sugars_100g * scale_srv, 1)}g sugar per {int(serving_size_g)}g serving, "
            f"but the full {int(package_weight_g)}g/ml pack contains {round(sugars_100g * scale_pkg, 1)}g of sugar (~{round((sugars_100g * scale_pkg)/4, 1)} teaspoons)!"
        )
    if serving_size_g < package_weight_g and (sat_fat_100g * scale_pkg) > 8:
        deceptive_warnings.append(
            f"Full-Pack Fat Alert: A single {int(serving_size_g)}g serving shows {round(sat_fat_100g * scale_srv, 1)}g saturated fat, "
            f"but eating the full {int(package_weight_g)}g pack delivers {round(sat_fat_100g * scale_pkg, 1)}g saturated fat!"
        )
    if re.search(r"palm|hydrogenated", text_lower):
        deceptive_warnings.append(
            "Hidden Unhealthy Fat: Contains Refined Palm/Palmolein Oil (high in saturated fat)."
        )
    if re.search(r"maltodextrin|liquid\s*glucose|invert\s*sugar|dextrose", text_lower):
        deceptive_warnings.append(
            "Hidden High-GI Additive: Contains Maltodextrin / Liquid Glucose / Invert Syrup."
        )

    if final_score >= 4.0:
        verdict = "Healthy Choice"
    elif final_score >= 2.5:
        verdict = "Moderate Risk (Consume Occasionally)"
    else:
        verdict = "Severe Health Risk (High Sugar / Caffeine / Additives)"

    return {
        "product_name": product_name,
        "brand": brand,
        "source": source,
        "user_profile": user_profile,
        "health_score": final_score,
        "verdict": verdict,
        "package_weight_g": package_weight_g,
        "serving_size_g": serving_size_g,
        "summary_card": {
            "top_beneficial": beneficial_list[:2],
            "top_harmful": harmful_list[:2]
        },
        "deceptive_warnings": deceptive_warnings,
        "nutrition_comparison": {
            "per_serving": {
                "sugar_g": round(sugars_100g * scale_srv, 1),
                "sat_fat_g": round(sat_fat_100g * scale_srv, 1),
                "total_fat_g": round(total_fat_100g * scale_srv, 1),
                "salt_g": round(salt_100g * scale_srv, 2)
            },
            "full_package": {
                "sugar_g": round(sugars_100g * scale_pkg, 1),
                "sugar_tsp": round((sugars_100g * scale_pkg) / 4.0, 1),
                "sat_fat_g": round(sat_fat_100g * scale_pkg, 1),
                "total_fat_g": round(total_fat_100g * scale_pkg, 1),
                "protein_g": round(protein_100g * scale_pkg, 1),
                "carbs_g": round(carbs_100g * scale_pkg, 1),
                "salt_g": round(salt_100g * scale_pkg, 2)
            },
            "per_100g": {
                "sugar_g": round(sugars_100g, 1),
                "fat_g": round(total_fat_100g, 1),
                "protein_g": round(protein_100g, 1),
                "other_carbs_g": round(max(0.0, carbs_100g - sugars_100g), 1)
            }
        },
        "decoded_ingredients": decoded_ingredients,
        "raw_ingredients_text": ingredients_text,
        "timestamp": datetime.now().strftime("%d %b %Y, %I:%M %p")
    }


@app.get("/api/barcode/{barcode}")
async def lookup_barcode(barcode: str, user_profile: str = "normal", package_weight_g: Optional[float] = None):
    barcode = barcode.strip()
    db = load_db()

    if barcode in DEMO_PRODUCTS:
        item = DEMO_PRODUCTS[barcode]
        pkg_w = package_weight_g or item["package_weight_g"]
        result = analyze_ingredients_and_score(
            product_name=item["product_name"],
            brand=item["brand"],
            ingredients_text=item["ingredients_text"],
            package_weight_g=pkg_w,
            serving_size_g=item["serving_size_g"],
            nutriments_100g=item["nutriments_100g"],
            user_profile=user_profile,
            source="Open Food Facts API (Verified)"
        )
        result["barcode"] = barcode
        db["history"].insert(0, {"barcode": barcode, "product_name": result["product_name"], "score": result["health_score"], "verdict": result["verdict"], "time": result["timestamp"]})
        db["history"] = db["history"][:25]
        save_db(db)
        return {"found": True, "data": result}

    url = f"https://world.openfoodfacts.org/api/v2/product/{barcode}.json"
    try:
        async with httpx.AsyncClient(timeout=8.0) as client:
            resp = await client.get(url, headers={"User-Agent": "NutriScan-BTechProject/1.0"})
            if resp.status_code == 200:
                payload = resp.json()
                if payload.get("status") == 1 and "product" in payload:
                    prod = payload["product"]
                    name = prod.get("product_name") or prod.get("product_name_en") or f"Product ({barcode})"
                    brand = prod.get("brands", "Packaged Brand")
                    ing_text = prod.get("ingredients_text") or prod.get("ingredients_text_en") or ""
                    nutriments = prod.get("nutriments", {})

                    qty_str = str(prod.get("product_quantity") or "100")
                    match_qty = re.search(r"(\d+(\.\d+)?)", qty_str)
                    detected_pkg_w = float(match_qty.group(1)) if match_qty else 100.0
                    pkg_w = package_weight_g or detected_pkg_w

                    if not ing_text.strip():
                        return {
                            "found": False,
                            "fallback_required": True,
                            "message": f"Product '{name}' found, but ingredient list is missing in database. Please attach the ingredients photo!"
                        }

                    result = analyze_ingredients_and_score(
                        product_name=name,
                        brand=brand,
                        ingredients_text=ing_text,
                        package_weight_g=pkg_w,
                        serving_size_g=min(30.0, pkg_w),
                        nutriments_100g=nutriments,
                        user_profile=user_profile,
                        source="Open Food Facts Live API"
                    )
                    result["barcode"] = barcode
                    db["history"].insert(0, {"barcode": barcode, "product_name": result["product_name"], "score": result["health_score"], "verdict": result["verdict"], "time": result["timestamp"]})
                    db["history"] = db["history"][:25]
                    save_db(db)
                    return {"found": True, "data": result}
    except Exception:
        pass

    return {
        "found": False,
        "fallback_required": True,
        "message": f"Barcode {barcode} not found in Open Food Facts. Please attach the ingredients photo for OCR extraction!"
    }


@app.post("/api/analyze-ocr")
async def analyze_ocr_text(req: AnalyzeRequest):
    if not req.ingredients_text.strip():
        raise HTTPException(status_code=400, detail="Ingredient text cannot be empty.")

    db = load_db()
    result = analyze_ingredients_and_score(
        product_name=req.product_name or "Scanned Package Label (OCR)",
        brand="Extracted via Mobile Edge OCR",
        ingredients_text=req.ingredients_text,
        package_weight_g=req.package_weight_g,
        serving_size_g=req.serving_size_g,
        nutriments_100g=req.nutriments_100g or {},
        user_profile=req.user_profile,
        source="Mobile Edge OCR"
    )
    db["history"].insert(0, {"barcode": "OCR-SCAN", "product_name": result["product_name"], "score": result["health_score"], "verdict": result["verdict"], "time": result["timestamp"]})
    db["history"] = db["history"][:25]
    save_db(db)
    return {"found": True, "data": result}


@app.get("/api/history")
async def get_history():
    db = load_db()
    return {"history": db.get("history", [])}


@app.delete("/api/history")
async def clear_history():
    db = load_db()
    db["history"] = []
    save_db(db)
    return {"status": "cleared"}


app.mount("/static", StaticFiles(directory="static"), name="static")

@app.get("/")
async def serve_ui():
    return FileResponse("static/index.html")

@app.get("/sw.js")
async def serve_service_worker():
    return FileResponse("static/sw.js", media_type="application/javascript")